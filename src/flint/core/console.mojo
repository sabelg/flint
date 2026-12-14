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
comptime KEY_HOME: Int = 268
comptime KEY_END: Int = 269

comptime LOG_LINES: Int = 64
comptime LINE_BYTES: Int = 256
comptime HISTORY_MAX: Int = 64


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
    var history: List[String]
    var history_pos: Int
    var draft_line: String

    def __init__(out self):
        self.open = False
        self.line = String()
        self.cursor = 0
        self._synced_len = 0
        self.log = List[String]()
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

    def say(mut self, text: String):
        self.log.append(text)
        if len(self.log) > LOG_LINES:
            _ = self.log.pop(0)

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

    def key(mut self, key: Int, mut cvars: CVarRegistry, shift: Bool = False):
        """One key pressed while the console is open (with cursor editing & history)."""
        self._sync_cursor()
        if key == KEY_ESCAPE:
            self.open = False
        elif key == KEY_ENTER:
            self.submit(cvars)
        elif key == KEY_TAB:
            self.complete(cvars)
        elif key == KEY_LEFT:
            if self.cursor > 0:
                self.cursor -= 1
        elif key == KEY_RIGHT:
            if self.cursor < self.line.byte_length():
                self.cursor += 1
        elif key == KEY_HOME:
            self.cursor = 0
        elif key == KEY_END:
            self.cursor = self.line.byte_length()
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
                var left = String(self.line[byte=0 : self.cursor - 1])
                var right = String(self.line[byte=self.cursor : n])
                self._set_line(left + right, self.cursor - 1)
        elif key == KEY_DELETE:
            var n = self.line.byte_length()
            if self.cursor < n:
                var left = String(self.line[byte=0 : self.cursor])
                var right = String(self.line[byte=self.cursor + 1 : n])
                self._set_line(left + right, self.cursor)
        else:
            var byte = typed_byte(key, shift)
            if byte >= 0:
                self.insert_ascii(byte)

    def complete(mut self, cvars: CVarRegistry):
        """Extend the line to the longest built-in CVar, dynamic CVar, or `ConCommand` match."""
        self._sync_cursor()
        var prefix = self.line
        var shared = String()
        var matches = 0
        var total = cvars.count()
        for index in range(total):
            var name = cvars.entry(index).name
            if not name.startswith(prefix):
                continue
            if matches == 0:
                shared = name
            else:
                var keep = 0
                var limit = min(shared.byte_length(), name.byte_length())
                while keep < limit and shared.as_bytes()[keep] == name.as_bytes()[keep]:
                    keep += 1
                var kept = String(shared[byte=0:keep])
                shared = kept^
            matches += 1
        for ci in range(len(cvars.commands)):
            var name = cvars.commands[ci].name
            if not name.startswith(prefix):
                continue
            if matches == 0:
                shared = name
            else:
                var keep = 0
                var limit = min(shared.byte_length(), name.byte_length())
                while keep < limit and shared.as_bytes()[keep] == name.as_bytes()[keep]:
                    keep += 1
                var kept = String(shared[byte=0:keep])
                shared = kept^
            matches += 1
        var builtin_cmds = [String("save_cvars")]
        for bi in range(len(builtin_cmds)):
            var name = builtin_cmds[bi]
            if not name.startswith(prefix):
                continue
            if matches == 0:
                shared = name
            else:
                var keep = 0
                var limit = min(shared.byte_length(), name.byte_length())
                while keep < limit and shared.as_bytes()[keep] == name.as_bytes()[keep]:
                    keep += 1
                var kept = String(shared[byte=0:keep])
                shared = kept^
            matches += 1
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
            var name = cvar_entry(index).name
            if not name.startswith(prefix):
                continue
            if matches == 0:
                shared = name
            else:
                var keep = 0
                var limit = min(shared.byte_length(), name.byte_length())
                while keep < limit and shared.as_bytes()[keep] == name.as_bytes()[keep]:
                    keep += 1
                var kept = String(shared[byte=0:keep])
                shared = kept^
            matches += 1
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
        if words[0] == "list":
            self.list(cvars, words[1] if len(words) > 1 else String())
            return
        if words[0] == "log":
            if len(words) == 3:
                if apply_log_settings(words[1] + "=" + words[2]) == 0:
                    self.say("log takes a category or level or echo, then a level")
                    return
            var shown = String()
            for category in range(LOG_CATEGORIES):
                shown += category_name(category) + "=" + level_name(category_level(category)) + " "
            self.say(shown)
            return
        if words[0] == "mem":
            for line in memory_summary(6):
                self.say(line)
            return
        if words[0] == "reset":
            if len(words) >= 2:
                var h = cvars.find_handle(words[1])
                if not h.valid():
                    self.say("no variable " + words[1])
                elif cvars.reset_to_default(h):
                    self.say(cvars.describe(h.index))
                else:
                    self.say("cannot reset " + words[1])
            else:
                self.say("usage: reset <cvar>")
            return
        if words[0] == "save_cvars":
            var path = words[1] if len(words) > 1 else String("cvars.cfg")
            if cvars.save_archive(path):
                self.say("saved archived cvars -> " + path)
            else:
                self.say("failed to save archived cvars -> " + path)
            return
        if words[0] == "crash":
            if len(words) == 2 and words[1] == "segv":
                self.say("crashing: " + String(load(8)))
            elif len(words) == 2 and words[1] == "abort":
                external_call["abort", NoneType]()
            else:
                self.say("crash segv or crash abort: ends the game with a crash report")
            return

        # Execute registered ConCommand if matched
        var cmd_args = List[String]()
        for wi in range(1, len(words)):
            cmd_args.append(words[wi])
        var cmd_res = cvars.exec_command(words[0], cmd_args)
        if cmd_res[0]:
            if cmd_res[1].byte_length() > 0:
                self.say(cmd_res[1])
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
