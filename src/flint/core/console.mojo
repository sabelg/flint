"""The developer console: one line of text that reads and sets console variables.

The grave key opens it. While it is open `NativeRuntime.update_console` gives it
each key pressed and then mutes the input, so the simulation sees nothing held
and a recording made meanwhile stores that silence. Key codes are the engine's
fixed physical mapping, and variable names need no shift, so it has no notion of
layouts or capitals.

    debug.lights        flip a flag, or show a number
    debug.range 80      set a value
    list                every variable and its value
    list light          those with this in the name
    log                 every log category's level
    log gpu debug       one category's level (trace debug info warn error fatal off follow)
    crash segv          crash on purpose, to try the crash handler (also: crash abort)
    Tab                 finish a name, as far as it is unique
"""
from std.ffi import external_call
from flint.core.anchor import load
from flint.core.log import LOG_CATEGORIES, apply_log_settings, category_level, category_name, level_name
from flint.core.cvars import (
    CVAR_COUNT,
    CVAR_TYPE_BOOL,
    CVarHandle,
    CVarRegistry,
    ConsoleVars,
    cvar_entry,
    parse_value,
)
from flint.core.memory import memory_summary

comptime KEY_ESCAPE: Int = 256
comptime KEY_ENTER: Int = 257
comptime KEY_TAB: Int = 258
comptime KEY_BACKSPACE: Int = 259
comptime KEY_DELETE: Int = 261
comptime KEY_RIGHT: Int = 262
comptime KEY_LEFT: Int = 263
comptime KEY_DOWN: Int = 264
comptime KEY_UP: Int = 265
comptime KEY_PAGE_UP: Int = 266
comptime KEY_PAGE_DOWN: Int = 267
comptime KEY_HOME: Int = 268
comptime KEY_END: Int = 269

comptime LOG_LINES: Int = 512
comptime LINE_BYTES: Int = 256
comptime HISTORY_MAX: Int = 64
comptime CONSOLE_PANEL_HEIGHT: Int = 224
comptime CONSOLE_LOG_TOP_Y: Int = 36
comptime CONSOLE_LOG_LINE_H: Int = 13
comptime CONSOLE_PROMPT_RESERVED_H: Int = 34


def console_visible_log_window(
    total_lines: Int,
    panel_h: Int = CONSOLE_PANEL_HEIGHT,
    scroll_offset: Int = 0,
) -> Tuple[Int, Int]:
    """Computes the tail-windowed `[start, end)` log slice that fits strictly inside `panel_h` (#026)."""
    if total_lines <= 0:
        return (0, 0)
    var avail_h = max(CONSOLE_LOG_LINE_H, panel_h - CONSOLE_LOG_TOP_Y - CONSOLE_PROMPT_RESERVED_H)
    var max_vis = max(1, avail_h // CONSOLE_LOG_LINE_H)
    var max_scroll = max(0, total_lines - max_vis)
    var clamped_scroll = max(0, min(max_scroll, scroll_offset))
    var end_idx = max(0, total_lines - clamped_scroll)
    var start_idx = max(0, end_idx - max_vis)
    return (start_idx, end_idx)


def _utf8_seq_len(lead: UInt8) -> Int:
    if lead < 0x80:
        return 1
    if (lead & 0xE0) == 0xC0:
        return 2
    if (lead & 0xF0) == 0xE0:
        return 3
    if (lead & 0xF8) == 0xF0:
        return 4
    return 1


def _utf8_prev_boundary(s: String, pos: Int) -> Int:
    var b = s.as_bytes()
    var p = max(0, min(len(b), pos))
    if p <= 0:
        return 0
    p -= 1
    while p > 0 and (Int(b[p]) & 0xC0) == 0x80:
        p -= 1
    return p


def _utf8_next_boundary(s: String, pos: Int) -> Int:
    var b = s.as_bytes()
    var n = len(b)
    var p = max(0, min(n, pos))
    if p >= n:
        return n
    var step = _utf8_seq_len(b[p])
    var nxt = min(n, p + step)
    while nxt < n and (Int(b[nxt]) & 0xC0) == 0x80:
        nxt += 1
    return nxt


def utf8_scalar_count_prefix(s: String, byte_end: Int) -> Int:
    """Returns the number of UTF-8 Unicode scalars in `s[byte=0:byte_end]` (#026/#099)."""
    var b = s.as_bytes()
    var limit = max(0, min(len(b), byte_end))
    var count = 0
    for i in range(limit):
        if (Int(b[i]) & 0xC0) != 0x80:
            count += 1
    return count


def _cmd_list(args: List[String], cv_ptr: Pointer[CVarRegistry, MutAnyOrigin]) -> String:
    """Registered `list [filter]` `ConCommand` listing CVars and `ConCommand`s (#026)."""
    ref cvars = cv_ptr[unsafe_offset=0]
    var part = args[0] if len(args) > 0 else String()
    var out = String()
    var shown = 0
    var total = cvars.count()
    for index in range(total):
        var entry = cvars.entry(index)
        if part in entry.name:
            if shown > 0:
                out += "\n"
            out += cvars.describe(index) + "   " + entry.help
            shown += 1
    for ci in range(len(cvars.commands)):
        ref cmd = cvars.commands[ci]
        if part in cmd.name:
            if shown > 0:
                out += "\n"
            out += "[cmd] " + cmd.name + "   " + cmd.help
            shown += 1
    if shown == 0:
        return "nothing matches " + part
    return out^


def _cmd_log(args: List[String], _cv_ptr: Pointer[CVarRegistry, MutAnyOrigin]) -> String:
    """Registered `log [<cat> <lvl>]` `ConCommand` showing or updating log levels (#026)."""
    if len(args) == 2:
        if apply_log_settings(args[0] + "=" + args[1]) == 0:
            return "log takes a category or level or echo, then a level"
    var shown = String()
    for category in range(LOG_CATEGORIES):
        shown += category_name(category) + "=" + level_name(category_level(category)) + " "
    return shown^


def _cmd_mem(_args: List[String], _cv_ptr: Pointer[CVarRegistry, MutAnyOrigin]) -> String:
    """Registered `mem` `ConCommand` printing engine memory budget summary (#026)."""
    var lines = memory_summary(6)
    var out = String()
    for i in range(len(lines)):
        if i > 0:
            out += "\n"
        out += lines[i]
    return out^


def _cmd_reset(args: List[String], cv_ptr: Pointer[CVarRegistry, MutAnyOrigin]) -> String:
    """Registered `reset <cvar>` `ConCommand` restoring a CVar to its default value (#026)."""
    ref cvars = cv_ptr[unsafe_offset=0]
    if len(args) < 1:
        return "usage: reset <cvar>"
    var h = cvars.find_handle(args[0])
    if not h.valid():
        return "no variable " + args[0]
    if cvars.reset_to_default(h):
        return cvars.describe(h.index)
    return "cannot reset " + args[0]


def _cmd_crash(args: List[String], _cv_ptr: Pointer[CVarRegistry, MutAnyOrigin]) -> String:
    """Registered `crash <segv|abort>` `ConCommand` testing the crash handler (#026)."""
    if len(args) == 1 and args[0] == "segv":
        return "crashing: " + String(load(8))
    if len(args) == 1 and args[0] == "abort":
        external_call["abort", NoneType]()
        return String()
    return "crash segv or crash abort: ends the game with a crash report"


def register_builtin_console_commands(mut cvars: CVarRegistry) -> Int:
    """Registers `list`, `log`, `mem`, `reset`, and `crash` as first-class `ConCommand`s (#026).
    Idempotent: preserves any existing custom override registered under the same name."""
    var added = 0
    if cvars.find_command("list") < 0:
        _ = cvars.register_command("list", "list CVars and commands [filter]", _cmd_list)
        added += 1
    if cvars.find_command("log") < 0:
        _ = cvars.register_command("log", "show or set log category level [cat lvl]", _cmd_log)
        added += 1
    if cvars.find_command("mem") < 0:
        _ = cvars.register_command("mem", "show memory budget summary", _cmd_mem)
        added += 1
    if cvars.find_command("reset") < 0:
        _ = cvars.register_command("reset", "reset <cvar> to its default value", _cmd_reset)
        added += 1
    if cvars.find_command("crash") < 0:
        _ = cvars.register_command("crash", "crash segv|abort to test crash handler", _cmd_crash)
        added += 1
    return added


def _lcp_update(mut shared: String, mut matches: Int, candidate: String, prefix: String):
    if not candidate.startswith(prefix):
        return
    if matches == 0:
        shared = candidate
    else:
        var keep = 0
        var limit = min(shared.byte_length(), candidate.byte_length())
        while keep < limit and shared.as_bytes()[keep] == candidate.as_bytes()[keep]:
            keep += 1
        var kept = String(shared[byte=0:keep])
        shared = kept^
    matches += 1


def typed_byte(key: Int, shift: Bool = False) -> Int:
    """The printable ASCII byte this key types, or -1.

    Physical letter key codes `65..90` produce lowercase unless `shift=True`.
    All other printable ASCII bytes (`32..126`) pass through directly so paths,
    quotes, punctuation, and mixed-case string CVar values can be typed live.
    """
    if key >= 65 and key <= 90:
        return key if shift else (key + 32)
    if key >= 32 and key <= 126:
        return key
    return -1


struct DevConsole(Copyable, Movable):
    var open: Bool
    var line: String
    var cursor: Int
    var _synced_len: Int
    var log: List[String]
    var scroll_offset: Int
    var history: List[String]
    var history_pos: Int
    var draft_line: String

    def __init__(out self):
        self.open = False
        self.line = String()
        self.cursor = 0
        self._synced_len = 0
        self.log = List[String]()
        self.scroll_offset = 0
        self.history = List[String]()
        self.history_pos = 0
        self.draft_line = String()

    def _sync_cursor(mut self):
        var n = self.line.byte_length()
        if n != self._synced_len:
            self.cursor = n
            self._synced_len = n
        elif self.cursor < 0:
            self.cursor = 0
        elif self.cursor > n:
            self.cursor = n

    def _set_line(mut self, text: String, cursor_pos: Int = -1):
        self.line = text
        var n = self.line.byte_length()
        self._synced_len = n
        if cursor_pos < 0 or cursor_pos > n:
            self.cursor = n
        else:
            self.cursor = cursor_pos

    def cursor_column(self) -> Int:
        """Returns the UTF-8 scalar column index of the caret in `self.line` (#026/#099)."""
        return utf8_scalar_count_prefix(self.line, self.cursor)

    def say(mut self, text: String):
        self.log.append(text)
        if len(self.log) > LOG_LINES:
            _ = self.log.pop(0)
        self.scroll_offset = 0

    def scroll_log(mut self, delta_lines: Int, panel_h: Int = CONSOLE_PANEL_HEIGHT):
        """Adjusts tail-windowed scrollback offset (`> 0` scrolls up into history, `< 0` toward tail)."""
        var avail_h = max(CONSOLE_LOG_LINE_H, panel_h - CONSOLE_LOG_TOP_Y - CONSOLE_PROMPT_RESERVED_H)
        var max_vis = max(1, avail_h // CONSOLE_LOG_LINE_H)
        var max_scroll = max(0, len(self.log) - max_vis)
        self.scroll_offset = max(0, min(max_scroll, self.scroll_offset + delta_lines))

    def insert_ascii(mut self, byte: Int):
        """Inserts a single printable ASCII byte at `self.cursor`."""
        self._sync_cursor()
        if byte < 32 or byte > 126 or self.line.byte_length() >= LINE_BYTES:
            return
        var n = self.line.byte_length()
        if self.cursor == n:
            self.line += chr(byte)
            self.cursor = n + 1
            self._synced_len = n + 1
            return
        var left = String(self.line[byte=0 : self.cursor])
        var right = String(self.line[byte=self.cursor : n])
        self._set_line(left + chr(byte) + right, self.cursor + 1)

    def insert_text(mut self, text: String):
        """Inserts UTF-8 text at `self.cursor`, filtering control bytes and respecting `LINE_BYTES` (#026)."""
        self._sync_cursor()
        if text.byte_length() == 0:
            return
        var raw = text.as_bytes()
        var rem = LINE_BYTES - self.line.byte_length()
        if rem <= 0:
            return
        var clean = List[UInt8](capacity=min(len(raw), rem))
        var i = 0
        while i < len(raw):
            var b = raw[i]
            if b < 0x80:
                if b >= 32 and b <= 126:
                    if len(clean) + 1 > rem:
                        break
                    clean.append(b)
                i += 1
            else:
                var slen = _utf8_seq_len(b)
                if i + slen > len(raw):
                    break
                if len(clean) + slen > rem:
                    break
                var valid_cont = True
                for k in range(1, slen):
                    if (Int(raw[i + k]) & 0xC0) != 0x80:
                        valid_cont = False
                        break
                if valid_cont:
                    for k in range(slen):
                        clean.append(raw[i + k])
                    i += slen
                else:
                    i += 1
        if len(clean) == 0:
            return
        var chunk = String(unsafe_from_utf8=clean)
        var chunk_len = chunk.byte_length()
        var n = self.line.byte_length()
        if self.cursor == n:
            self.line += chunk
            self.cursor = n + chunk_len
            self._synced_len = n + chunk_len
            return
        var left = String(self.line[byte=0 : self.cursor])
        var right = String(self.line[byte=self.cursor : n])
        self._set_line(left + chunk + right, self.cursor + chunk_len)

    def paste(mut self, clipboard_text: String):
        """Pastes clipboard UTF-8 text into the single-line console prompt (#026)."""
        if clipboard_text.byte_length() == 0:
            return
        # Stop at first newline or strip trailing CR/LF so pasted commands don't jam multi-line garbage.
        var raw = clipboard_text.as_bytes()
        var end = len(raw)
        for i in range(len(raw)):
            if raw[i] == 10 or raw[i] == 13:
                end = i
                break
        if end > 0:
            self.insert_text(String(clipboard_text[byte=0:end]))

    def key(mut self, key: Int, mut cvars: CVarRegistry, shift: Bool = False):
        """One key pressed while the console is open (UTF-8 cursor editing, history & scrollback)."""
        self._sync_cursor()
        if key == KEY_ESCAPE:
            self.open = False
        elif key == KEY_ENTER:
            self.submit(cvars)
        elif key == KEY_TAB:
            self.complete(cvars)
        elif key == KEY_LEFT:
            self.cursor = _utf8_prev_boundary(self.line, self.cursor)
        elif key == KEY_RIGHT:
            self.cursor = _utf8_next_boundary(self.line, self.cursor)
        elif key == KEY_HOME:
            self.cursor = 0
        elif key == KEY_END:
            self.cursor = self.line.byte_length()
        elif key == KEY_PAGE_UP:
            self.scroll_log(4)
        elif key == KEY_PAGE_DOWN:
            self.scroll_log(-4)
        elif key == KEY_UP:
            if len(self.history) > 0:
                if self.history_pos == len(self.history):
                    self.draft_line = self.line
                if self.history_pos > 0:
                    self.history_pos -= 1
                    var hist_item = self.history[self.history_pos]
                    self._set_line(hist_item)
        elif key == KEY_DOWN:
            if self.history_pos < len(self.history):
                self.history_pos += 1
                if self.history_pos == len(self.history):
                    var draft_copy = self.draft_line
                    self._set_line(draft_copy)
                else:
                    var hist_item = self.history[self.history_pos]
                    self._set_line(hist_item)
        elif key == KEY_BACKSPACE:
            var n = self.line.byte_length()
            if self.cursor > 0 and n > 0:
                var prev_b = _utf8_prev_boundary(self.line, self.cursor)
                var left = String(self.line[byte=0:prev_b])
                var right = String(self.line[byte=self.cursor : n])
                self._set_line(left + right, prev_b)
        elif key == KEY_DELETE:
            var n = self.line.byte_length()
            if self.cursor < n:
                var next_b = _utf8_next_boundary(self.line, self.cursor)
                var left = String(self.line[byte=0 : self.cursor])
                var right = String(self.line[byte=next_b:n])
                self._set_line(left + right, self.cursor)
        else:
            var byte = typed_byte(key, shift)
            if byte >= 0:
                self.insert_ascii(byte)

    def _complete_argument(mut self, cvars: CVarRegistry, sp_idx: Int):
        var cmd = String(String(self.line[byte=0:sp_idx]).strip())
        var rest = String(self.line[byte=sp_idx + 1 :])
        var trailing_space = rest.endswith(" ")
        var raw_tokens = List[String]()
        for tok in rest.split(" "):
            if tok.byte_length() > 0:
                raw_tokens.append(String(tok))
        var arg_idx = len(raw_tokens) if trailing_space else max(0, len(raw_tokens) - 1)
        var arg_prefix = String() if (trailing_space or len(raw_tokens) == 0) else raw_tokens[len(raw_tokens) - 1]
        var base_prefix = cmd + " "
        var keep_toks = len(raw_tokens) if trailing_space else max(0, len(raw_tokens) - 1)
        for ti in range(keep_toks):
            base_prefix += raw_tokens[ti] + " "

        var shared = String()
        var matches = 0
        var append_space_if_unique = False

        if cmd == "reset" and arg_idx == 0:
            var total = cvars.count()
            for index in range(total):
                _lcp_update(shared, matches, cvars.entry(index).name, arg_prefix)
        elif cmd == "list" and arg_idx == 0:
            var total = cvars.count()
            for index in range(total):
                _lcp_update(shared, matches, cvars.entry(index).name, arg_prefix)
            for ci in range(len(cvars.commands)):
                _lcp_update(shared, matches, cvars.commands[ci].name, arg_prefix)
        elif cmd == "log":
            if arg_idx == 0:
                append_space_if_unique = True
                for category in range(LOG_CATEGORIES):
                    _lcp_update(shared, matches, category_name(category), arg_prefix)
                _lcp_update(shared, matches, String("level"), arg_prefix)
                _lcp_update(shared, matches, String("echo"), arg_prefix)
            elif arg_idx == 1:
                for lvl in [
                    String("trace"),
                    String("debug"),
                    String("info"),
                    String("warn"),
                    String("error"),
                    String("fatal"),
                    String("off"),
                    String("follow"),
                ]:
                    _lcp_update(shared, matches, lvl, arg_prefix)
        elif cmd == "crash" and arg_idx == 0:
            _lcp_update(shared, matches, String("segv"), arg_prefix)
            _lcp_update(shared, matches, String("abort"), arg_prefix)

        if matches > 0:
            var next_line = base_prefix + shared
            if matches == 1 and append_space_if_unique:
                next_line += " "
            self._set_line(next_line)

    def complete(mut self, cvars: CVarRegistry):
        """Extend the line to the longest built-in CVar, dynamic CVar, `ConCommand`, or argument match (#026)."""
        self._sync_cursor()
        var sp = self.line.find(" ").or_else(-1)
        if sp > 0:
            self._complete_argument(cvars, sp)
            return
        var prefix = self.line
        var shared = String()
        var matches = 0
        var total = cvars.count()
        for index in range(total):
            _lcp_update(shared, matches, cvars.entry(index).name, prefix)
        for ci in range(len(cvars.commands)):
            _lcp_update(shared, matches, cvars.commands[ci].name, prefix)
        # Ensure built-in console commands are completable even on a freshly constructed immutable CVarRegistry.
        for bname in [String("list"), String("log"), String("mem"), String("reset"), String("crash")]:
            if cvars.find_command(bname) < 0:
                _lcp_update(shared, matches, bname, prefix)
        if matches > 0:
            self._set_line(shared)
        if matches == 1:
            self._set_line(self.line + " ")

    def complete(mut self):
        """Backwards-compatible completion over built-in CVars when no `CVarRegistry` instance is passed."""
        self._sync_cursor()
        var prefix = self.line
        var shared = String()
        var matches = 0
        for index in range(CVAR_COUNT):
            _lcp_update(shared, matches, cvar_entry(index).name, prefix)
        if matches > 0:
            self._set_line(shared)
        if matches == 1:
            self._set_line(self.line + " ")

    def _record_history(mut self, cmd: String):
        if cmd.byte_length() == 0:
            return
        if len(self.history) == 0 or self.history[len(self.history) - 1] != cmd:
            self.history.append(cmd)
            if len(self.history) > HISTORY_MAX:
                _ = self.history.pop(0)
        self.history_pos = len(self.history)
        self.draft_line = String()

    def submit(mut self, mut cvars: CVarRegistry):
        _ = register_builtin_console_commands(cvars)
        var words = List[String]()
        for word in self.line.split(" "):
            if word.byte_length() > 0:
                words.append(String(word))
        var typed = self.line
        self._set_line(String(), 0)
        if len(words) == 0:
            return
        self._record_history(typed)
        self.say("> " + typed)

        # Execute registered ConCommand (including built-in list/log/mem/reset/crash & save_cvars/load_cvars)
        var cmd_args = List[String]()
        for wi in range(1, len(words)):
            cmd_args.append(words[wi])
        var cmd_res = cvars.exec_command(words[0], cmd_args)
        if cmd_res[0]:
            if cmd_res[1].byte_length() > 0:
                for out_line in cmd_res[1].split("\n"):
                    self.say(String(out_line))
            return

        var index = cvars.find(words[0])
        if index < 0:
            self.say("no variable " + words[0])
            return
        if len(words) > 1:
            # Join remainder for string CVars with spaces
            var val_text = words[1]
            for wi in range(2, len(words)):
                val_text += " " + words[wi]
            var res = cvars.set_from_text(index, val_text)
            self.say(res[1])
            return
        elif cvars.metas[index].kind == CVAR_TYPE_BOOL:
            var toggled = cvars.set_bool(CVarHandle(index), not cvars.on(index))
            if not toggled:
                self.say("cannot modify " + words[0])
                return
        self.say(cvars.describe(index))

    def list(mut self, cvars: CVarRegistry, part: String):
        var shown = 0
        var total = cvars.count()
        for index in range(total):
            var entry = cvars.entry(index)
            if part in entry.name:
                self.say(cvars.describe(index) + "   " + entry.help)
                shown += 1
        for ci in range(len(cvars.commands)):
            ref cmd = cvars.commands[ci]
            if part in cmd.name:
                self.say("[cmd] " + cmd.name + "   " + cmd.help)
                shown += 1
        if shown == 0:
            self.say("nothing matches " + part)
