"""Flint Pure-Mojo 1.3 Shader Frontend: Lexer, Recursive-Descent Typed AST, Bidirectional Type Checker,
Struct Methods Lowering, Generic `comptime` Monomorphization & Mojo <-> WGSL Source Maps
(`flint.render.mojo_shader_ast`).

Provides a genuine multi-pass compiler frontend in 100% Pure Mojo 1.3 (zero external deps):
  1. Indentation-aware Lexer / Tokenizer (`tokenize_mojo_shader`) emitting exact 1-based
     `(line, col)` tokens including `INDENT`/`DEDENT`, multi-char operators, uint/float literals,
     decorators `@`, and `#` comment stripping.
  2. Recursive-Descent Typed Expression & Statement AST Parser (`parse_and_typecheck_mojo_shader`)
     with arena-allocated `AstExprPool` and full operator precedence.
  3. Pre-Lowering Transformations producing clean `lowered_mojo` ready for WGSL emission:
     - **Struct Methods Lowering**: hoists `struct S: def m(self, ...)` to top-level
       `def S_m(self_v: S, ...)`, rewrites `self.` -> `self_v.`, tracks variable types, and
       rewrites method calls `obj.m(a)` -> `S_m(obj, a)`.
     - **Generic `comptime` Monomorphization**: specializes `def f[K: Int](...)` at call sites
       `f[4](v)` into concrete `def f_4(...)` (substituting `K` -> `4`) and rewrites `f[4](v)`
       to `f_4(v)`.
     - **Nested Structs Validation**: detects nested struct fields and rejects circular struct
       recursion via 3-color DFS cycle detection.
  4. Bidirectional Expression Type Inference (`infer_mojo_expr_type`): literals, scoped variables,
     struct fields, vector swizzles (`.x`/`.xy`/`.xyz`/`.xyzw`/`.rgb`/`.rgba`), matrix-vector
     products (`Mat3 * Vec3 -> Vec3`, `Mat4 * Vec4 -> Vec4`), GPU builtins, and strict mismatch
     diagnostics in `type_errors`.
  5. Mojo <-> WGSL Source Map Builders (`build_source_map`, `map_wgsl_line_to_mojo`,
     `format_source_map_json`).
"""

from std.collections import List


# ============================================================================
# 1. Public Token Kinds & Token Struct
# ============================================================================

comptime TOK_IDENT: Int = 1
comptime TOK_INT: Int = 2
comptime TOK_FLOAT: Int = 3
comptime TOK_OP: Int = 4
comptime TOK_PUNCT: Int = 5
comptime TOK_KEYWORD: Int = 6
comptime TOK_NEWLINE: Int = 7
comptime TOK_INDENT: Int = 8
comptime TOK_DEDENT: Int = 9
comptime TOK_EOF: Int = 10


def token_kind_name(kind: Int) -> String:
    if kind == TOK_IDENT:
        return String("IDENT")
    if kind == TOK_INT:
        return String("INT")
    if kind == TOK_FLOAT:
        return String("FLOAT")
    if kind == TOK_OP:
        return String("OP")
    if kind == TOK_PUNCT:
        return String("PUNCT")
    if kind == TOK_KEYWORD:
        return String("KEYWORD")
    if kind == TOK_NEWLINE:
        return String("NEWLINE")
    if kind == TOK_INDENT:
        return String("INDENT")
    if kind == TOK_DEDENT:
        return String("DEDENT")
    if kind == TOK_EOF:
        return String("EOF")
    return String("UNKNOWN")


@fieldwise_init
struct ShaderToken(Copyable, Movable):
    var kind: Int
    var text: String
    var line: Int
    var col: Int


# ============================================================================
# 2. Public Typed AST & Source Map Structs
# ============================================================================


@fieldwise_init
struct AstField(Copyable, Movable):
    var name: String
    var type_name: String
    var attr: String
    var line: Int


struct AstStructDecl(Copyable, Movable):
    var name: String
    var fields: List[AstField]
    var methods: List[String]
    var has_nested_struct: Bool
    var line: Int

    def __init__(out self):
        self.name = String("")
        self.fields = List[AstField]()
        self.methods = List[String]()
        self.has_nested_struct = False
        self.line = 0

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.fields = copy.fields.copy()
        self.methods = copy.methods.copy()
        self.has_nested_struct = copy.has_nested_struct
        self.line = copy.line


struct AstFuncDecl(Copyable, Movable):
    var name: String
    var owner_struct: String
    var generic_params: List[String]
    var params: List[AstField]
    var return_type: String
    var line: Int
    var end_line: Int

    def __init__(out self):
        self.name = String("")
        self.owner_struct = String("")
        self.generic_params = List[String]()
        self.params = List[AstField]()
        self.return_type = String("")
        self.line = 0
        self.end_line = 0

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.owner_struct = copy.owner_struct
        self.generic_params = copy.generic_params.copy()
        self.params = copy.params.copy()
        self.return_type = copy.return_type
        self.line = copy.line
        self.end_line = copy.end_line


@fieldwise_init
struct SourceMapEntry(Copyable, Movable):
    var wgsl_line: Int
    var mojo_line: Int
    var pass_tag: String


struct ShaderAstModule(Copyable, Movable):
    var tokens_count: Int
    var structs: List[AstStructDecl]
    var functions: List[AstFuncDecl]
    var type_errors: List[String]
    var lowered_mojo: String
    var source_map: List[SourceMapEntry]
    var methods_lowered: Int
    var generics_monomorphized: Int
    var nested_structs_found: Int
    var ok: Bool

    def __init__(out self):
        self.tokens_count = 0
        self.structs = List[AstStructDecl]()
        self.functions = List[AstFuncDecl]()
        self.type_errors = List[String]()
        self.lowered_mojo = String("")
        self.source_map = List[SourceMapEntry]()
        self.methods_lowered = 0
        self.generics_monomorphized = 0
        self.nested_structs_found = 0
        self.ok = False

    def __init__(out self, *, copy: Self):
        self.tokens_count = copy.tokens_count
        self.structs = copy.structs.copy()
        self.functions = copy.functions.copy()
        self.type_errors = copy.type_errors.copy()
        self.lowered_mojo = copy.lowered_mojo
        self.source_map = copy.source_map.copy()
        self.methods_lowered = copy.methods_lowered
        self.generics_monomorphized = copy.generics_monomorphized
        self.nested_structs_found = copy.nested_structs_found
        self.ok = copy.ok


# ============================================================================
# 3. Byte-Safe String Helpers
# ============================================================================


def _is_alpha(c: UInt8) -> Bool:
    return (c >= UInt8(65) and c <= UInt8(90)) or (c >= UInt8(97) and c <= UInt8(122)) or c == UInt8(95)


def _is_digit(c: UInt8) -> Bool:
    return c >= UInt8(48) and c <= UInt8(57)


def _is_hex_digit(c: UInt8) -> Bool:
    return _is_digit(c) or (c >= UInt8(65) and c <= UInt8(70)) or (c >= UInt8(97) and c <= UInt8(102))


def _is_ident_cont(c: UInt8) -> Bool:
    return _is_alpha(c) or _is_digit(c)


def _slice_str(s: String, start: Int, end: Int) -> String:
    var b = s.as_bytes()
    var hi = end if end < len(b) else len(b)
    var lo = start if start > 0 else 0
    var out = String("")
    for i in range(lo, hi):
        out += chr(Int(b[i]))
    return out


def _strip_ws(s: String) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (b[lo] == UInt8(32) or b[lo] == UInt8(9) or b[lo] == UInt8(13) or b[lo] == UInt8(10)):
        lo += 1
    while hi > lo and (b[hi - 1] == UInt8(32) or b[hi - 1] == UInt8(9) or b[hi - 1] == UInt8(13) or b[hi - 1] == UInt8(10)):
        hi -= 1
    var out = String("")
    for i in range(lo, hi):
        out += chr(Int(b[i]))
    return out


def _split_lines_raw(src: String) -> List[String]:
    var out = List[String]()
    var b = src.as_bytes()
    var cur = String("")
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(13):
            continue
        if c == UInt8(10):
            out.append(cur)
            cur = String("")
        else:
            cur += chr(Int(c))
    if cur.byte_length() > 0 or len(out) == 0:
        out.append(cur)
    return out^


def _repeat_spaces(n: Int) -> String:
    var out = String("")
    for _ in range(n):
        out += " "
    return out


def _is_keyword(word: String) -> Bool:
    return (
        word == "def"
        or word == "struct"
        or word == "var"
        or word == "comptime"
        or word == "if"
        or word == "elif"
        or word == "else"
        or word == "for"
        or word == "in"
        or word == "while"
        or word == "return"
        or word == "break"
        or word == "continue"
        or word == "pass"
        or word == "and"
        or word == "or"
        or word == "not"
        or word == "True"
        or word == "False"
        or word == "mut"
        or word == "out"
        or word == "fn"
        or word == "let"
        or word == "import"
        or word == "from"
    )


def _is_two_char_op(c0: UInt8, c1: UInt8) -> Bool:
    # ->, ==, !=, <=, >=, +=, -=, *=, /=, %=, >>, <<, //, **, &=, |=, ^=
    if c0 == UInt8(45) and c1 == UInt8(62):  # ->
        return True
    if c0 == UInt8(61) and c1 == UInt8(61):  # ==
        return True
    if c0 == UInt8(33) and c1 == UInt8(61):  # !=
        return True
    if c0 == UInt8(60) and c1 == UInt8(61):  # <=
        return True
    if c0 == UInt8(62) and c1 == UInt8(61):  # >=
        return True
    if c0 == UInt8(43) and c1 == UInt8(61):  # +=
        return True
    if c0 == UInt8(45) and c1 == UInt8(61):  # -=
        return True
    if c0 == UInt8(42) and c1 == UInt8(61):  # *=
        return True
    if c0 == UInt8(47) and c1 == UInt8(61):  # /=
        return True
    if c0 == UInt8(37) and c1 == UInt8(61):  # %=
        return True
    if c0 == UInt8(62) and c1 == UInt8(62):  # >>
        return True
    if c0 == UInt8(60) and c1 == UInt8(60):  # <<
        return True
    if c0 == UInt8(47) and c1 == UInt8(47):  # //
        return True
    if c0 == UInt8(42) and c1 == UInt8(42):  # **
        return True
    if c0 == UInt8(38) and c1 == UInt8(61):  # &=
        return True
    if c0 == UInt8(124) and c1 == UInt8(61):  # |=
        return True
    if c0 == UInt8(94) and c1 == UInt8(61):  # ^=
        return True
    return False


def _is_single_op(c: UInt8) -> Bool:
    # + - * / % = < > & | ^ ~ !
    return (
        c == UInt8(43)
        or c == UInt8(45)
        or c == UInt8(42)
        or c == UInt8(47)
        or c == UInt8(37)
        or c == UInt8(61)
        or c == UInt8(60)
        or c == UInt8(62)
        or c == UInt8(38)
        or c == UInt8(124)
        or c == UInt8(94)
        or c == UInt8(126)
        or c == UInt8(33)
    )


def _is_punct(c: UInt8) -> Bool:
    # ( ) [ ] { } : , . ; @
    return (
        c == UInt8(40)
        or c == UInt8(41)
        or c == UInt8(91)
        or c == UInt8(93)
        or c == UInt8(123)
        or c == UInt8(125)
        or c == UInt8(58)
        or c == UInt8(44)
        or c == UInt8(46)
        or c == UInt8(59)
        or c == UInt8(64)
    )


# ============================================================================
# 4. Real Indentation-Aware Lexer / Tokenizer
# ============================================================================


def tokenize_mojo_shader(src: String) -> List[ShaderToken]:
    """Tokenize Pure-Mojo shader source into `ShaderToken`s with `INDENT`/`DEDENT` and 1-based `(line, col)`."""
    var tokens = List[ShaderToken]()
    var indent_stack = List[Int]()
    indent_stack.append(0)

    var b = src.as_bytes()
    var n = len(b)
    var i = 0
    var line = 1
    var col = 1
    var at_line_start = True
    var paren_depth = 0
    var line_has_tokens = False

    while i < n:
        # Handle indentation at the start of a physical line when outside parens/brackets
        if at_line_start:
            if paren_depth == 0:
                var scan = i
                var indent_cols = 0
                while scan < n and (b[scan] == UInt8(32) or b[scan] == UInt8(9) or b[scan] == UInt8(13)):
                    if b[scan] == UInt8(32):
                        indent_cols += 1
                    elif b[scan] == UInt8(9):
                        indent_cols += 4
                    scan += 1
                # Skip blank lines and comment-only lines without changing indentation
                if scan >= n:
                    break
                if b[scan] == UInt8(10):
                    i = scan + 1
                    line += 1
                    col = 1
                    continue
                if b[scan] == UInt8(35):  # '#'
                    while scan < n and b[scan] != UInt8(10):
                        scan += 1
                    if scan < n and b[scan] == UInt8(10):
                        i = scan + 1
                        line += 1
                        col = 1
                    else:
                        i = scan
                    continue

                # Non-blank code line: compare indentation with stack top
                var top_indent = indent_stack[len(indent_stack) - 1]
                if indent_cols > top_indent:
                    indent_stack.append(indent_cols)
                    tokens.append(ShaderToken(TOK_INDENT, String(""), line, 1))
                else:
                    while len(indent_stack) > 1 and indent_cols < indent_stack[len(indent_stack) - 1]:
                        _ = indent_stack.pop()
                        tokens.append(ShaderToken(TOK_DEDENT, String(""), line, 1))
                col = indent_cols + 1
                i = scan
                at_line_start = False
                line_has_tokens = False
            else:
                at_line_start = False

        if i >= n:
            break

        var c = b[i]

        # Skip horizontal whitespace and CR
        if c == UInt8(32) or c == UInt8(9) or c == UInt8(13):
            if c == UInt8(9):
                col += 4
            elif c == UInt8(32):
                col += 1
            i += 1
            continue

        # Comment '#' -> skip to end of line
        if c == UInt8(35):
            while i < n and b[i] != UInt8(10):
                i += 1
                col += 1
            continue

        # Newline
        if c == UInt8(10):
            if paren_depth == 0 and line_has_tokens:
                tokens.append(ShaderToken(TOK_NEWLINE, String("\n"), line, col))
            i += 1
            line += 1
            col = 1
            at_line_start = True
            line_has_tokens = False
            continue

        # String literal (triple or single quoted)
        if c == UInt8(34) or c == UInt8(39):
            var start_line = line
            var start_col = col
            var quote = c
            var txt = String("")
            var is_triple = (i + 2 < n and b[i + 1] == quote and b[i + 2] == quote)
            if is_triple:
                txt += chr(Int(quote)) + chr(Int(quote)) + chr(Int(quote))
                i += 3
                col += 3
                while i < n:
                    if i + 2 < n and b[i] == quote and b[i + 1] == quote and b[i + 2] == quote:
                        txt += chr(Int(quote)) + chr(Int(quote)) + chr(Int(quote))
                        i += 3
                        col += 3
                        break
                    if b[i] == UInt8(10):
                        txt += "\n"
                        i += 1
                        line += 1
                        col = 1
                    else:
                        txt += chr(Int(b[i]))
                        i += 1
                        col += 1
            else:
                txt += chr(Int(quote))
                i += 1
                col += 1
                while i < n and b[i] != UInt8(10):
                    var sc = b[i]
                    txt += chr(Int(sc))
                    i += 1
                    col += 1
                    if sc == UInt8(92) and i < n:  # backslash escape
                        txt += chr(Int(b[i]))
                        i += 1
                        col += 1
                        continue
                    if sc == quote:
                        break
            tokens.append(ShaderToken(TOK_IDENT, txt, start_line, start_col))
            line_has_tokens = True
            continue

        # Identifier or Keyword
        if _is_alpha(c):
            var start_col = col
            var txt = String("")
            while i < n and _is_ident_cont(b[i]):
                txt += chr(Int(b[i]))
                i += 1
                col += 1
            var kind = TOK_KEYWORD if _is_keyword(txt) else TOK_IDENT
            tokens.append(ShaderToken(kind, txt, line, start_col))
            line_has_tokens = True
            continue

        # Number literal (int, uint, hex, float, scientific notation, or leading-dot float `.5`)
        if _is_digit(c) or (c == UInt8(46) and i + 1 < n and _is_digit(b[i + 1])):
            var start_col = col
            var txt = String("")
            var is_float = False
            # Hex literal 0x...
            if c == UInt8(48) and i + 1 < n and (b[i + 1] == UInt8(120) or b[i + 1] == UInt8(88)):
                txt += chr(Int(b[i]))
                txt += chr(Int(b[i + 1]))
                i += 2
                col += 2
                while i < n and (_is_hex_digit(b[i]) or b[i] == UInt8(95)):
                    txt += chr(Int(b[i]))
                    i += 1
                    col += 1
                if i < n and (b[i] == UInt8(117) or b[i] == UInt8(85) or b[i] == UInt8(105) or b[i] == UInt8(73)):
                    txt += chr(Int(b[i]))
                    i += 1
                    col += 1
                tokens.append(ShaderToken(TOK_INT, txt, line, start_col))
                line_has_tokens = True
                continue

            if c == UInt8(46):
                is_float = True
                txt += "."
                i += 1
                col += 1
                while i < n and _is_digit(b[i]):
                    txt += chr(Int(b[i]))
                    i += 1
                    col += 1
            else:
                while i < n and _is_digit(b[i]):
                    txt += chr(Int(b[i]))
                    i += 1
                    col += 1
                if i < n and b[i] == UInt8(46):
                    # Decimal point if next char is digit or not an identifier start
                    if i + 1 >= n or not _is_alpha(b[i + 1]):
                        is_float = True
                        txt += "."
                        i += 1
                        col += 1
                        while i < n and _is_digit(b[i]):
                            txt += chr(Int(b[i]))
                            i += 1
                            col += 1

            # Exponent part: e/E [+-]? digits
            if i < n and (b[i] == UInt8(101) or b[i] == UInt8(69)):
                var exp_i = i + 1
                if exp_i < n and (b[exp_i] == UInt8(43) or b[exp_i] == UInt8(45)):
                    exp_i += 1
                if exp_i < n and _is_digit(b[exp_i]):
                    is_float = True
                    txt += chr(Int(b[i]))
                    i += 1
                    col += 1
                    if i < n and (b[i] == UInt8(43) or b[i] == UInt8(45)):
                        txt += chr(Int(b[i]))
                        i += 1
                        col += 1
                    while i < n and _is_digit(b[i]):
                        txt += chr(Int(b[i]))
                        i += 1
                        col += 1

            # Optional numeric suffix (u/i for int, f/h for float)
            if is_float:
                if i < n and (b[i] == UInt8(102) or b[i] == UInt8(104)):
                    txt += chr(Int(b[i]))
                    i += 1
                    col += 1
                tokens.append(ShaderToken(TOK_FLOAT, txt, line, start_col))
            else:
                if i < n and (b[i] == UInt8(117) or b[i] == UInt8(85) or b[i] == UInt8(105) or b[i] == UInt8(73)):
                    txt += chr(Int(b[i]))
                    i += 1
                    col += 1
                elif i < n and (b[i] == UInt8(102) or b[i] == UInt8(104)):
                    txt += chr(Int(b[i]))
                    i += 1
                    col += 1
                    is_float = True
                tokens.append(ShaderToken(TOK_FLOAT if is_float else TOK_INT, txt, line, start_col))
            line_has_tokens = True
            continue

        # Multi-character operators (2 chars)
        if i + 1 < n and _is_two_char_op(c, b[i + 1]):
            var op_txt = chr(Int(c)) + chr(Int(b[i + 1]))
            tokens.append(ShaderToken(TOK_OP, op_txt, line, col))
            i += 2
            col += 2
            line_has_tokens = True
            continue

        # Single-character operators
        if _is_single_op(c):
            tokens.append(ShaderToken(TOK_OP, chr(Int(c)), line, col))
            i += 1
            col += 1
            line_has_tokens = True
            continue

        # Punctuation (track paren/bracket depth for implicit line continuation)
        if _is_punct(c):
            if c == UInt8(40) or c == UInt8(91) or c == UInt8(123):
                paren_depth += 1
            elif c == UInt8(41) or c == UInt8(93) or c == UInt8(125):
                if paren_depth > 0:
                    paren_depth -= 1
            tokens.append(ShaderToken(TOK_PUNCT, chr(Int(c)), line, col))
            i += 1
            col += 1
            line_has_tokens = True
            continue

        # Fallback unknown byte: emit as punct and advance
        tokens.append(ShaderToken(TOK_PUNCT, chr(Int(c)), line, col))
        i += 1
        col += 1
        line_has_tokens = True

    # Ensure trailing NEWLINE before DEDENTs if last line had tokens
    if line_has_tokens:
        tokens.append(ShaderToken(TOK_NEWLINE, String("\n"), line, col))

    # Close all open indentation levels
    while len(indent_stack) > 1:
        _ = indent_stack.pop()
        tokens.append(ShaderToken(TOK_DEDENT, String(""), line, 1))

    tokens.append(ShaderToken(TOK_EOF, String(""), line, col))
    return tokens^


# ============================================================================
# 5. Recursive-Descent Expression AST (Arena-Allocated)
# ============================================================================

comptime EXPR_INT: Int = 1
comptime EXPR_FLOAT: Int = 2
comptime EXPR_BOOL: Int = 3
comptime EXPR_IDENT: Int = 4
comptime EXPR_UNARY: Int = 5
comptime EXPR_BINARY: Int = 6
comptime EXPR_MEMBER: Int = 7
comptime EXPR_CALL: Int = 8
comptime EXPR_METHOD_CALL: Int = 9
comptime EXPR_GENERIC_CALL: Int = 10
comptime EXPR_INDEX: Int = 11
comptime EXPR_PAREN: Int = 12


struct AstExprNode(Copyable, Movable):
    var kind: Int
    var text: String
    var op: String
    var inferred_type: String
    var line: Int
    var col: Int
    var lhs: Int
    var rhs: Int
    var args: List[Int]
    var type_args: List[String]

    def __init__(out self):
        self.kind = 0
        self.text = String("")
        self.op = String("")
        self.inferred_type = String("Unknown")
        self.line = 0
        self.col = 0
        self.lhs = -1
        self.rhs = -1
        self.args = List[Int]()
        self.type_args = List[String]()

    def __init__(out self, kind: Int, text: String, op: String, line: Int, col: Int):
        self.kind = kind
        self.text = text
        self.op = op
        self.inferred_type = String("Unknown")
        self.line = line
        self.col = col
        self.lhs = -1
        self.rhs = -1
        self.args = List[Int]()
        self.type_args = List[String]()

    def __init__(out self, *, copy: Self):
        self.kind = copy.kind
        self.text = copy.text
        self.op = copy.op
        self.inferred_type = copy.inferred_type
        self.line = copy.line
        self.col = copy.col
        self.lhs = copy.lhs
        self.rhs = copy.rhs
        self.args = copy.args.copy()
        self.type_args = copy.type_args.copy()


struct AstExprPool(Copyable, Movable):
    var nodes: List[AstExprNode]

    def __init__(out self):
        self.nodes = List[AstExprNode]()

    def __init__(out self, *, copy: Self):
        self.nodes = copy.nodes.copy()

    def add(mut self, var node: AstExprNode) -> Int:
        var idx = len(self.nodes)
        self.nodes.append(node^)
        return idx


struct _ExprParser(Copyable, Movable):
    var tokens: List[ShaderToken]
    var pos: Int
    var end: Int
    var pool: AstExprPool

    def __init__(out self, tokens: List[ShaderToken], start: Int, end: Int):
        self.tokens = tokens.copy()
        self.pos = start
        self.end = end
        self.pool = AstExprPool()

    def __init__(out self, *, copy: Self):
        self.tokens = copy.tokens.copy()
        self.pos = copy.pos
        self.end = copy.end
        self.pool = copy.pool.copy()

    def _at_end(self) -> Bool:
        if self.pos >= self.end or self.pos >= len(self.tokens):
            return True
        var k = self.tokens[self.pos].kind
        return k == TOK_EOF or k == TOK_NEWLINE

    def _peek(self) -> ShaderToken:
        if self.pos < self.end and self.pos < len(self.tokens):
            return self.tokens[self.pos].copy()
        return ShaderToken(TOK_EOF, String(""), 0, 0)

    def _peek_text(self) -> String:
        if self.pos < self.end and self.pos < len(self.tokens):
            return self.tokens[self.pos].text
        return String("")

    def _peek_kind(self) -> Int:
        if self.pos < self.end and self.pos < len(self.tokens):
            return self.tokens[self.pos].kind
        return TOK_EOF

    def _advance(mut self) -> ShaderToken:
        var t = self._peek()
        if self.pos < self.end:
            self.pos += 1
        return t^

    def _match_text(mut self, txt: String) -> Bool:
        if not self._at_end() and self._peek_text() == txt:
            self.pos += 1
            return True
        return False

    def parse_expr(mut self) -> Int:
        return self._parse_or()

    def _parse_or(mut self) -> Int:
        var left = self._parse_and()
        while not self._at_end() and self._peek_text() == "or":
            var tok = self._advance()
            var right = self._parse_and()
            var n = AstExprNode(EXPR_BINARY, String(""), tok.text, tok.line, tok.col)
            n.lhs = left
            n.rhs = right
            left = self.pool.add(n^)
        return left

    def _parse_and(mut self) -> Int:
        var left = self._parse_not()
        while not self._at_end() and self._peek_text() == "and":
            var tok = self._advance()
            var right = self._parse_not()
            var n = AstExprNode(EXPR_BINARY, String(""), tok.text, tok.line, tok.col)
            n.lhs = left
            n.rhs = right
            left = self.pool.add(n^)
        return left

    def _parse_not(mut self) -> Int:
        if not self._at_end() and self._peek_text() == "not":
            var tok = self._advance()
            var inner = self._parse_not()
            var n = AstExprNode(EXPR_UNARY, String(""), tok.text, tok.line, tok.col)
            n.lhs = inner
            return self.pool.add(n^)
        return self._parse_cmp()

    def _parse_cmp(mut self) -> Int:
        var left = self._parse_bitor()
        while not self._at_end():
            var t = self._peek_text()
            if t == "==" or t == "!=" or t == "<" or t == "<=" or t == ">" or t == ">=":
                var tok = self._advance()
                var right = self._parse_bitor()
                var n = AstExprNode(EXPR_BINARY, String(""), tok.text, tok.line, tok.col)
                n.lhs = left
                n.rhs = right
                left = self.pool.add(n^)
            else:
                break
        return left

    def _parse_bitor(mut self) -> Int:
        var left = self._parse_bitxor()
        while not self._at_end() and self._peek_text() == "|":
            var tok = self._advance()
            var right = self._parse_bitxor()
            var n = AstExprNode(EXPR_BINARY, String(""), tok.text, tok.line, tok.col)
            n.lhs = left
            n.rhs = right
            left = self.pool.add(n^)
        return left

    def _parse_bitxor(mut self) -> Int:
        var left = self._parse_bitand()
        while not self._at_end() and self._peek_text() == "^":
            var tok = self._advance()
            var right = self._parse_bitand()
            var n = AstExprNode(EXPR_BINARY, String(""), tok.text, tok.line, tok.col)
            n.lhs = left
            n.rhs = right
            left = self.pool.add(n^)
        return left

    def _parse_bitand(mut self) -> Int:
        var left = self._parse_shift()
        while not self._at_end() and self._peek_text() == "&":
            var tok = self._advance()
            var right = self._parse_shift()
            var n = AstExprNode(EXPR_BINARY, String(""), tok.text, tok.line, tok.col)
            n.lhs = left
            n.rhs = right
            left = self.pool.add(n^)
        return left

    def _parse_shift(mut self) -> Int:
        var left = self._parse_add()
        while not self._at_end():
            var t = self._peek_text()
            if t == "<<" or t == ">>":
                var tok = self._advance()
                var right = self._parse_add()
                var n = AstExprNode(EXPR_BINARY, String(""), tok.text, tok.line, tok.col)
                n.lhs = left
                n.rhs = right
                left = self.pool.add(n^)
            else:
                break
        return left

    def _parse_add(mut self) -> Int:
        var left = self._parse_mul()
        while not self._at_end():
            var t = self._peek_text()
            if t == "+" or t == "-":
                var tok = self._advance()
                var right = self._parse_mul()
                var n = AstExprNode(EXPR_BINARY, String(""), tok.text, tok.line, tok.col)
                n.lhs = left
                n.rhs = right
                left = self.pool.add(n^)
            else:
                break
        return left

    def _parse_mul(mut self) -> Int:
        var left = self._parse_unary()
        while not self._at_end():
            var t = self._peek_text()
            if t == "*" or t == "/" or t == "%" or t == "//":
                var tok = self._advance()
                var right = self._parse_unary()
                var n = AstExprNode(EXPR_BINARY, String(""), tok.text, tok.line, tok.col)
                n.lhs = left
                n.rhs = right
                left = self.pool.add(n^)
            else:
                break
        return left

    def _parse_unary(mut self) -> Int:
        if not self._at_end():
            var t = self._peek_text()
            if t == "-" or t == "+" or t == "~" or t == "!":
                var tok = self._advance()
                var inner = self._parse_unary()
                var n = AstExprNode(EXPR_UNARY, String(""), tok.text, tok.line, tok.col)
                n.lhs = inner
                return self.pool.add(n^)
        return self._parse_postfix()

    def _parse_call_args(mut self) -> List[Int]:
        var args = List[Int]()
        if not self._at_end() and self._peek_text() != ")":
            while not self._at_end():
                var a = self.parse_expr()
                if a >= 0:
                    args.append(a)
                if not self._match_text(","):
                    break
                if not self._at_end() and self._peek_text() == ")":
                    break
        _ = self._match_text(")")
        return args^

    def _parse_postfix(mut self) -> Int:
        var node_idx = self._parse_primary()
        if node_idx < 0:
            return -1

        while not self._at_end():
            var t = self._peek_text()
            if t == ".":
                var dot_tok = self._advance()
                var mem_tok = self._advance()
                if not self._at_end() and self._peek_text() == "(":
                    _ = self._advance()
                    var args = self._parse_call_args()
                    var mc = AstExprNode(EXPR_METHOD_CALL, mem_tok.text, String("."), dot_tok.line, dot_tok.col)
                    mc.lhs = node_idx
                    mc.args = args^
                    node_idx = self.pool.add(mc^)
                else:
                    var mem = AstExprNode(EXPR_MEMBER, mem_tok.text, String("."), dot_tok.line, dot_tok.col)
                    mem.lhs = node_idx
                    node_idx = self.pool.add(mem^)
            elif t == "(":
                var lp = self._advance()
                var args = self._parse_call_args()
                var call = AstExprNode(EXPR_CALL, String(""), String("("), lp.line, lp.col)
                call.lhs = node_idx
                call.args = args^
                node_idx = self.pool.add(call^)
            elif t == "[":
                # Could be either generic comptime call `fn[4](v)` or array indexing `arr[idx]`.
                # Peek ahead past matching `]` to see if `(` follows!
                var lb_pos = self.pos
                var depth = 0
                var scan = lb_pos
                var rb_pos = -1
                while scan < self.end and scan < len(self.tokens):
                    var st = self.tokens[scan].text
                    if st == "[":
                        depth += 1
                    elif st == "]":
                        depth -= 1
                        if depth == 0:
                            rb_pos = scan
                            break
                    scan += 1

                var is_generic_call = (
                    rb_pos > lb_pos
                    and rb_pos + 1 < self.end
                    and rb_pos + 1 < len(self.tokens)
                    and self.tokens[rb_pos + 1].text == "("
                )
                if is_generic_call:
                    var lb_tok = self._advance()
                    # Capture raw comptime/type argument strings split by top-level `,`
                    var type_args = List[String]()
                    var cur_ta = String("")
                    var nested = 0
                    while self.pos < rb_pos:
                        var tok_i = self._advance()
                        if tok_i.text == "[" or tok_i.text == "(":
                            nested += 1
                            cur_ta += tok_i.text
                        elif tok_i.text == "]" or tok_i.text == ")":
                            if nested > 0:
                                nested -= 1
                            cur_ta += tok_i.text
                        elif tok_i.text == "," and nested == 0:
                            var cleaned = _strip_ws(cur_ta)
                            if cleaned.byte_length() > 0:
                                type_args.append(cleaned)
                            cur_ta = String("")
                        else:
                            cur_ta += tok_i.text
                    var tail_ta = _strip_ws(cur_ta)
                    if tail_ta.byte_length() > 0:
                        type_args.append(tail_ta)
                    _ = self._match_text("]")
                    _ = self._match_text("(")
                    var call_args = self._parse_call_args()
                    var gc = AstExprNode(EXPR_GENERIC_CALL, String(""), String("["), lb_tok.line, lb_tok.col)
                    gc.lhs = node_idx
                    gc.type_args = type_args^
                    gc.args = call_args^
                    node_idx = self.pool.add(gc^)
                else:
                    var lb_tok = self._advance()
                    var idx_expr = self.parse_expr()
                    _ = self._match_text("]")
                    var idx_node = AstExprNode(EXPR_INDEX, String(""), String("["), lb_tok.line, lb_tok.col)
                    idx_node.lhs = node_idx
                    idx_node.rhs = idx_expr
                    node_idx = self.pool.add(idx_node^)
            else:
                break
        return node_idx

    def _parse_primary(mut self) -> Int:
        if self._at_end():
            return -1
        var tok = self._peek()
        if tok.kind == TOK_INT:
            _ = self._advance()
            return self.pool.add(AstExprNode(EXPR_INT, tok.text, String(""), tok.line, tok.col))
        if tok.kind == TOK_FLOAT:
            _ = self._advance()
            return self.pool.add(AstExprNode(EXPR_FLOAT, tok.text, String(""), tok.line, tok.col))
        if tok.kind == TOK_KEYWORD and (tok.text == "True" or tok.text == "False"):
            _ = self._advance()
            return self.pool.add(AstExprNode(EXPR_BOOL, tok.text, String(""), tok.line, tok.col))
        if tok.kind == TOK_IDENT:
            _ = self._advance()
            return self.pool.add(AstExprNode(EXPR_IDENT, tok.text, String(""), tok.line, tok.col))
        if tok.text == "(":
            _ = self._advance()
            var inner = self.parse_expr()
            _ = self._match_text(")")
            var p = AstExprNode(EXPR_PAREN, String(""), String("("), tok.line, tok.col)
            p.lhs = inner
            return self.pool.add(p^)
        # Unrecognized token: consume to prevent infinite loops
        _ = self._advance()
        return self.pool.add(AstExprNode(EXPR_IDENT, tok.text, String(""), tok.line, tok.col))


# ============================================================================
# 6. Bidirectional Type System & Type Inference
# ============================================================================


def _normalize_type_name(raw_t: String) -> String:
    var t = _strip_ws(raw_t)
    if t == "f32" or t == "Float" or t == "Float32":
        return String("Float32")
    if t == "f16" or t == "Float16":
        return String("Float16")
    if t == "i32" or t == "Int32":
        return String("Int32")
    if t == "Int":
        return String("Int32")
    if t == "u32" or t == "UInt32":
        return String("UInt32")
    if t == "bool" or t == "Bool":
        return String("Bool")
    if t == "vec2<f32>" or t == "Vec2" or t == "SIMD[DType.float32, 2]":
        return String("Vec2")
    if t == "vec3<f32>" or t == "Vec3" or t == "SIMD[DType.float32, 3]":
        return String("Vec3")
    if t == "vec4<f32>" or t == "Vec4" or t == "SIMD[DType.float32, 4]":
        return String("Vec4")
    if t == "vec2<i32>" or t == "IVec2":
        return String("IVec2")
    if t == "vec3<i32>" or t == "IVec3":
        return String("IVec3")
    if t == "vec4<i32>" or t == "IVec4":
        return String("IVec4")
    if t == "vec2<u32>" or t == "UVec2":
        return String("UVec2")
    if t == "vec3<u32>" or t == "UVec3":
        return String("UVec3")
    if t == "vec4<u32>" or t == "UVec4":
        return String("UVec4")
    if t == "mat3x3<f32>" or t == "Mat3":
        return String("Mat3")
    if t == "mat4x4<f32>" or t == "Mat4":
        return String("Mat4")
    return t


def _extract_array_elem_type(t: String) -> String:
    var s = _strip_ws(t)
    if not (s.startswith("Array[") and s.endswith("]")):
        return String("")
    var inner = _slice_str(s, 6, s.byte_length() - 1)
    var b = inner.as_bytes()
    var depth = 0
    for i in range(len(b)):
        if b[i] == UInt8(91) or b[i] == UInt8(40):
            depth += 1
        elif b[i] == UInt8(93) or b[i] == UInt8(41):
            if depth > 0:
                depth -= 1
        elif b[i] == UInt8(44) and depth == 0:
            return _normalize_type_name(_slice_str(inner, 0, i))
    return _normalize_type_name(inner)


def _vec_dim(t: String) -> Int:
    if t == "Vec2" or t == "IVec2" or t == "UVec2":
        return 2
    if t == "Vec3" or t == "IVec3" or t == "UVec3":
        return 3
    if t == "Vec4" or t == "IVec4" or t == "UVec4":
        return 4
    return 0


def _vec_scalar_type(t: String) -> String:
    if t == "Vec2" or t == "Vec3" or t == "Vec4":
        return String("Float32")
    if t == "IVec2" or t == "IVec3" or t == "IVec4":
        return String("Int32")
    if t == "UVec2" or t == "UVec3" or t == "UVec4":
        return String("UInt32")
    return String("Unknown")


def _make_vec_type(scalar: String, dim: Int) -> String:
    if dim == 1:
        return scalar
    if scalar == "Float32":
        if dim == 2:
            return String("Vec2")
        if dim == 3:
            return String("Vec3")
        if dim == 4:
            return String("Vec4")
    if scalar == "Int32":
        if dim == 2:
            return String("IVec2")
        if dim == 3:
            return String("IVec3")
        if dim == 4:
            return String("IVec4")
    if scalar == "UInt32":
        if dim == 2:
            return String("UVec2")
        if dim == 3:
            return String("UVec3")
        if dim == 4:
            return String("UVec4")
    return String("Unknown")


def _check_swizzle(base_type: String, swiz: String) -> Tuple[String, String]:
    """Validate and infer a vector swizzle (`.x`, `.xy`, `.rgb`, `.xyzw`). Returns `(type, err)`."""
    var dim = _vec_dim(base_type)
    if dim == 0:
        return (String("Unknown"), String(""))
    var sb = swiz.as_bytes()
    var slen = len(sb)
    if slen < 1 or slen > 4:
        return (String("Unknown"), "Invalid swizzle '." + swiz + "' on '" + base_type + "'")

    var is_xyzw = True
    var is_rgba = True
    var max_idx = -1
    for i in range(slen):
        var c = sb[i]
        var idx_xy = -1
        if c == UInt8(120):  # x
            idx_xy = 0
        elif c == UInt8(121):  # y
            idx_xy = 1
        elif c == UInt8(122):  # z
            idx_xy = 2
        elif c == UInt8(119):  # w
            idx_xy = 3
        else:
            is_xyzw = False

        var idx_rg = -1
        if c == UInt8(114):  # r
            idx_rg = 0
        elif c == UInt8(103):  # g
            idx_rg = 1
        elif c == UInt8(98):  # b
            idx_rg = 2
        elif c == UInt8(97):  # a
            idx_rg = 3
        else:
            is_rgba = False

        if idx_xy > max_idx:
            max_idx = idx_xy
        if idx_rg > max_idx:
            max_idx = idx_rg

    if not is_xyzw and not is_rgba:
        return (String("Unknown"), "Invalid swizzle '." + swiz + "' on '" + base_type + "'")
    if max_idx >= dim:
        return (
            String("Unknown"),
            "Swizzle '." + swiz + "' out of bounds for '" + base_type + "'",
        )
    var scalar = _vec_scalar_type(base_type)
    return (_make_vec_type(scalar, slen), String(""))


def _lookup_var_type(name: String, var_names: List[String], var_types: List[String]) -> String:
    var i = len(var_names) - 1
    while i >= 0:
        if var_names[i] == name:
            return _normalize_type_name(var_types[i])
        i -= 1
    return String("Unknown")


def _lookup_struct_idx(name: String, structs: List[AstStructDecl]) -> Int:
    for i in range(len(structs)):
        if structs[i].name == name:
            return i
    return -1


def _lookup_struct_field_type(struct_name: String, field_name: String, structs: List[AstStructDecl]) -> String:
    var si = _lookup_struct_idx(struct_name, structs)
    if si < 0:
        return String("Unknown")
    for j in range(len(structs[si].fields)):
        if structs[si].fields[j].name == field_name:
            return _normalize_type_name(structs[si].fields[j].type_name)
    return String("Unknown")


def _lookup_func_return_type(
    name: String,
    owner_struct: String,
    functions: List[AstFuncDecl],
) -> String:
    for i in range(len(functions)):
        if functions[i].name == name and functions[i].owner_struct == owner_struct:
            if functions[i].return_type.byte_length() > 0:
                return _normalize_type_name(functions[i].return_type)
            return String("Void")
    # Fallback: check mangled hoisted method name or top-level function
    if owner_struct.byte_length() > 0:
        var mangled = owner_struct + "_" + name
        for i in range(len(functions)):
            if functions[i].name == mangled and functions[i].owner_struct.byte_length() == 0:
                if functions[i].return_type.byte_length() > 0:
                    return _normalize_type_name(functions[i].return_type)
                return String("Void")
    return String("Unknown")


def _is_type_constructor(name: String, structs: List[AstStructDecl]) -> String:
    if name == "Float32" or name == "f32" or name == "Float":
        return String("Float32")
    if name == "Float16" or name == "f16":
        return String("Float16")
    if name == "Int32" or name == "i32" or name == "Int":
        return String("Int32")
    if name == "UInt32" or name == "u32":
        return String("UInt32")
    if name == "Bool" or name == "bool":
        return String("Bool")
    if name == "Vec2" or name == "vec2":
        return String("Vec2")
    if name == "Vec3" or name == "vec3":
        return String("Vec3")
    if name == "Vec4" or name == "vec4":
        return String("Vec4")
    if name == "IVec2":
        return String("IVec2")
    if name == "IVec3":
        return String("IVec3")
    if name == "IVec4":
        return String("IVec4")
    if name == "UVec2":
        return String("UVec2")
    if name == "UVec3":
        return String("UVec3")
    if name == "UVec4":
        return String("UVec4")
    if name == "Mat3":
        return String("Mat3")
    if name == "Mat4":
        return String("Mat4")
    if _lookup_struct_idx(name, structs) >= 0:
        return name
    return String("")


def _infer_builtin_return_type(fn_name: String, arg_types: List[String]) -> String:
    if fn_name == "dot" or fn_name == "length" or fn_name == "distance" or fn_name == "determinant":
        return String("Float32")
    if fn_name == "cross":
        return String("Vec3")
    if (
        fn_name == "texture_sample"
        or fn_name == "textureSample"
        or fn_name == "texture_sample_level"
        or fn_name == "textureSampleLevel"
        or fn_name == "texture_load"
        or fn_name == "textureLoad"
    ):
        return String("Vec4")
    if fn_name == "texture_dimensions" or fn_name == "textureDimensions":
        return String("UVec2")
    if fn_name == "array_length" or fn_name == "arrayLength":
        return String("UInt32")
    if (
        fn_name == "atomic_load"
        or fn_name == "atomicLoad"
        or fn_name == "atomic_add"
        or fn_name == "atomicAdd"
        or fn_name == "atomic_sub"
        or fn_name == "atomicSub"
        or fn_name == "atomic_min"
        or fn_name == "atomicMin"
        or fn_name == "atomic_max"
        or fn_name == "atomicMax"
        or fn_name == "atomic_exchange"
        or fn_name == "atomicExchange"
    ):
        return String("UInt32")
    if fn_name == "all" or fn_name == "any":
        return String("Bool")
    if fn_name == "workgroup_barrier" or fn_name == "workgroupBarrier" or fn_name == "storage_barrier":
        return String("Void")

    # Type-preserving unary/multi-arg math builtins
    if (
        fn_name == "normalize"
        or fn_name == "abs"
        or fn_name == "sign"
        or fn_name == "floor"
        or fn_name == "ceil"
        or fn_name == "round"
        or fn_name == "trunc"
        or fn_name == "fract"
        or fn_name == "sin"
        or fn_name == "cos"
        or fn_name == "tan"
        or fn_name == "asin"
        or fn_name == "acos"
        or fn_name == "atan"
        or fn_name == "atan2"
        or fn_name == "sinh"
        or fn_name == "cosh"
        or fn_name == "tanh"
        or fn_name == "exp"
        or fn_name == "exp2"
        or fn_name == "log"
        or fn_name == "log2"
        or fn_name == "sqrt"
        or fn_name == "rsqrt"
        or fn_name == "inverseSqrt"
        or fn_name == "inversesqrt"
        or fn_name == "saturate"
        or fn_name == "degrees"
        or fn_name == "radians"
        or fn_name == "dpdx"
        or fn_name == "dpdy"
        or fn_name == "fwidth"
        or fn_name == "reflect"
        or fn_name == "refract"
        or fn_name == "faceforward"
        or fn_name == "transpose"
        or fn_name == "select"
    ):
        if len(arg_types) > 0:
            return arg_types[0]
        return String("Float32")

    # Broadcast-aware multi-arg builtins (e.g., clamp(v, 0.0, 1.0), mix(a, b, t), fma(a, b, c), min, max, pow, step, smoothstep)
    if (
        fn_name == "clamp"
        or fn_name == "mix"
        or fn_name == "lerp"
        or fn_name == "fma"
        or fn_name == "min"
        or fn_name == "max"
        or fn_name == "pow"
        or fn_name == "step"
        or fn_name == "smoothstep"
    ):
        for i in range(len(arg_types)):
            if _vec_dim(arg_types[i]) > 0:
                return arg_types[i]
        if len(arg_types) > 0:
            return arg_types[0]
        return String("Float32")

    return String("")


def _types_compatible(expected: String, actual: String) -> Bool:
    var exp_t = _normalize_type_name(expected)
    var act_t = _normalize_type_name(actual)
    if exp_t == "Unknown" or act_t == "Unknown" or exp_t.byte_length() == 0:
        return True
    if exp_t == act_t:
        return True
    if (exp_t == "Float32" and act_t == "Float16") or (exp_t == "Float16" and act_t == "Float32"):
        return True
    return False


def _infer_expr_node(
    mut pool: AstExprPool,
    idx: Int,
    expected_type: String,
    var_names: List[String],
    var_types: List[String],
    structs: List[AstStructDecl],
    functions: List[AstFuncDecl],
    mut errors: List[String],
) -> String:
    if idx < 0 or idx >= len(pool.nodes):
        return String("Unknown")

    var kind = pool.nodes[idx].kind
    var text = pool.nodes[idx].text
    var op = pool.nodes[idx].op
    var line = pool.nodes[idx].line
    var lhs = pool.nodes[idx].lhs
    var rhs = pool.nodes[idx].rhs

    var result = String("Unknown")

    if kind == EXPR_INT:
        var tb = text.as_bytes()
        var last_c = tb[len(tb) - 1] if len(tb) > 0 else UInt8(0)
        if last_c == UInt8(117) or last_c == UInt8(85):
            result = String("UInt32")
        else:
            result = String("Int32")
    elif kind == EXPR_FLOAT:
        var tb = text.as_bytes()
        var last_c = tb[len(tb) - 1] if len(tb) > 0 else UInt8(0)
        if last_c == UInt8(104):
            result = String("Float16")
        else:
            result = String("Float32")
    elif kind == EXPR_BOOL:
        result = String("Bool")
    elif kind == EXPR_IDENT:
        result = _lookup_var_type(text, var_names, var_types)
    elif kind == EXPR_PAREN:
        result = _infer_expr_node(pool, lhs, expected_type, var_names, var_types, structs, functions, errors)
    elif kind == EXPR_UNARY:
        var inner_t = _infer_expr_node(pool, lhs, expected_type, var_names, var_types, structs, functions, errors)
        if op == "not" or op == "!":
            result = String("Bool")
        else:
            result = inner_t
    elif kind == EXPR_BINARY:
        var lt = _infer_expr_node(pool, lhs, String("Unknown"), var_names, var_types, structs, functions, errors)
        var rt = _infer_expr_node(pool, rhs, String("Unknown"), var_names, var_types, structs, functions, errors)
        if op == "==" or op == "!=" or op == "<" or op == "<=" or op == ">" or op == ">=" or op == "and" or op == "or":
            result = String("Bool")
        elif op == "*":
            if lt == "Mat3" and rt == "Vec3":
                result = String("Vec3")
            elif lt == "Vec3" and rt == "Mat3":
                result = String("Vec3")
            elif lt == "Mat3" and rt == "Mat3":
                result = String("Mat3")
            elif lt == "Mat4" and rt == "Vec4":
                result = String("Vec4")
            elif lt == "Vec4" and rt == "Mat4":
                result = String("Vec4")
            elif lt == "Mat4" and rt == "Mat4":
                result = String("Mat4")
            elif (lt == "Mat3" and rt == "Float32") or (lt == "Float32" and rt == "Mat3"):
                result = String("Mat3")
            elif (lt == "Mat4" and rt == "Float32") or (lt == "Float32" and rt == "Mat4"):
                result = String("Mat4")
            elif (lt == "Mat3" and _vec_dim(rt) > 0 and rt != "Vec3") or (lt == "Mat4" and _vec_dim(rt) > 0 and rt != "Vec4"):
                errors.append(
                    "Line " + String(line) + ": Incompatible matrix-vector multiplication '" + lt + " * " + rt + "'"
                )
                result = String("Unknown")
            elif lt == rt:
                result = lt
            elif _vec_dim(lt) > 0 and rt == _vec_scalar_type(lt):
                result = lt
            elif _vec_dim(rt) > 0 and lt == _vec_scalar_type(rt):
                result = rt
            elif _vec_dim(lt) > 0 and _vec_dim(rt) > 0 and lt != rt:
                errors.append(
                    "Line " + String(line) + ": Incompatible vector multiplication '" + lt + " * " + rt + "'"
                )
                result = String("Unknown")
            elif lt != "Unknown":
                result = lt
            else:
                result = rt
        elif op == "+" or op == "-" or op == "/" or op == "%" or op == "//":
            if lt == rt:
                result = lt
            elif _vec_dim(lt) > 0 and rt == _vec_scalar_type(lt):
                result = lt
            elif _vec_dim(rt) > 0 and lt == _vec_scalar_type(rt):
                result = rt
            elif _vec_dim(lt) > 0 and _vec_dim(rt) > 0 and lt != rt:
                errors.append(
                    "Line " + String(line) + ": Incompatible vector arithmetic '" + lt + " " + op + " " + rt + "'"
                )
                result = String("Unknown")
            elif lt != "Unknown":
                result = lt
            else:
                result = rt
        else:
            # Bitwise &, |, ^, <<, >>
            result = lt if lt != "Unknown" else rt
    elif kind == EXPR_MEMBER:
        var base_t = _infer_expr_node(pool, lhs, String("Unknown"), var_names, var_types, structs, functions, errors)
        if _vec_dim(base_t) > 0:
            var sw = _check_swizzle(base_t, text)
            result = sw[0]
            if sw[1].byte_length() > 0:
                errors.append("Line " + String(line) + ": " + sw[1])
        elif _lookup_struct_idx(base_t, structs) >= 0:
            var ft = _lookup_struct_field_type(base_t, text, structs)
            if ft == "Unknown":
                errors.append(
                    "Line " + String(line) + ": Struct '" + base_t + "' has no field '" + text + "'"
                )
            result = ft
        else:
            result = String("Unknown")
    elif kind == EXPR_INDEX:
        var base_t = _infer_expr_node(pool, lhs, String("Unknown"), var_names, var_types, structs, functions, errors)
        _ = _infer_expr_node(pool, rhs, String("Int32"), var_names, var_types, structs, functions, errors)
        var elem_t = _extract_array_elem_type(base_t)
        if elem_t.byte_length() > 0:
            result = elem_t
        elif base_t == "Mat3":
            result = String("Vec3")
        elif base_t == "Mat4":
            result = String("Vec4")
        elif _vec_dim(base_t) > 0:
            result = _vec_scalar_type(base_t)
        else:
            result = String("Unknown")
    elif kind == EXPR_METHOD_CALL:
        var recv_t = _infer_expr_node(pool, lhs, String("Unknown"), var_names, var_types, structs, functions, errors)
        var args_copy = pool.nodes[idx].args.copy()
        for ai in range(len(args_copy)):
            _ = _infer_expr_node(pool, args_copy[ai], String("Unknown"), var_names, var_types, structs, functions, errors)
        if _lookup_struct_idx(recv_t, structs) >= 0:
            result = _lookup_func_return_type(text, recv_t, functions)
        else:
            result = String("Unknown")
    elif kind == EXPR_CALL or kind == EXPR_GENERIC_CALL:
        var arg_types = List[String]()
        var args_copy = pool.nodes[idx].args.copy()
        for ai in range(len(args_copy)):
            var at = _infer_expr_node(pool, args_copy[ai], String("Unknown"), var_names, var_types, structs, functions, errors)
            arg_types.append(at)
        var callee_name = String("")
        if lhs >= 0 and lhs < len(pool.nodes) and pool.nodes[lhs].kind == EXPR_IDENT:
            callee_name = pool.nodes[lhs].text
        if callee_name.byte_length() > 0:
            var ctor_t = _is_type_constructor(callee_name, structs)
            if ctor_t.byte_length() > 0:
                result = ctor_t
            else:
                var builtin_t = _infer_builtin_return_type(callee_name, arg_types)
                if builtin_t.byte_length() > 0:
                    result = builtin_t
                else:
                    result = _lookup_func_return_type(callee_name, String(""), functions)
        else:
            result = String("Unknown")

    pool.nodes[idx].inferred_type = result
    return result


def infer_mojo_expr_type(
    expr_src: String,
    var_names: List[String],
    var_types: List[String],
    structs: List[AstStructDecl],
    functions: List[AstFuncDecl],
) -> String:
    """Bidirectionally infer the exact Mojo shader type of an expression string."""
    var toks = tokenize_mojo_shader(expr_src)
    var ep = _ExprParser(toks, 0, len(toks))
    var root = ep.parse_expr()
    var dummy_errs = List[String]()
    return _infer_expr_node(ep.pool, root, String("Unknown"), var_names, var_types, structs, functions, dummy_errs)


def infer_mojo_expr_type(
    expr_src: String,
    var_names: List[String],
    var_types: List[String],
) -> String:
    """Infer the Mojo shader type of an expression with variable bindings."""
    var empty_structs = List[AstStructDecl]()
    var empty_funcs = List[AstFuncDecl]()
    return infer_mojo_expr_type(expr_src, var_names, var_types, empty_structs, empty_funcs)


def infer_mojo_expr_type(expr_src: String) -> String:
    """Infer the Mojo shader type of a standalone expression (literals/constructors/builtins)."""
    var empty_names = List[String]()
    var empty_types = List[String]()
    var empty_structs = List[AstStructDecl]()
    var empty_funcs = List[AstFuncDecl]()
    return infer_mojo_expr_type(expr_src, empty_names, empty_types, empty_structs, empty_funcs)


# ============================================================================
# 7. Internal Lowering Data Structures & AST Rewriting Emitter
# ============================================================================


struct _RawMethodDef(Copyable, Movable):
    var owner_struct: String
    var name: String
    var generic_params: List[String]
    var generic_param_types: List[String]
    var params: List[AstField]
    var return_type: String
    var return_attr: String
    var decorators: List[String]
    var line: Int
    var end_line: Int
    var body_start: Int
    var body_end: Int

    def __init__(out self):
        self.owner_struct = String("")
        self.name = String("")
        self.generic_params = List[String]()
        self.generic_param_types = List[String]()
        self.params = List[AstField]()
        self.return_type = String("")
        self.return_attr = String("")
        self.decorators = List[String]()
        self.line = 0
        self.end_line = 0
        self.body_start = 0
        self.body_end = 0

    def __init__(out self, *, copy: Self):
        self.owner_struct = copy.owner_struct
        self.name = copy.name
        self.generic_params = copy.generic_params.copy()
        self.generic_param_types = copy.generic_param_types.copy()
        self.params = copy.params.copy()
        self.return_type = copy.return_type
        self.return_attr = copy.return_attr
        self.decorators = copy.decorators.copy()
        self.line = copy.line
        self.end_line = copy.end_line
        self.body_start = copy.body_start
        self.body_end = copy.body_end


struct _MonoJob(Copyable, Movable):
    var fn_idx: Int
    var type_args: List[String]
    var mangled_name: String

    def __init__(out self):
        self.fn_idx = -1
        self.type_args = List[String]()
        self.mangled_name = String("")

    def __init__(out self, fn_idx: Int, var type_args: List[String], mangled_name: String):
        self.fn_idx = fn_idx
        self.type_args = type_args^
        self.mangled_name = mangled_name

    def __init__(out self, *, copy: Self):
        self.fn_idx = copy.fn_idx
        self.type_args = copy.type_args.copy()
        self.mangled_name = copy.mangled_name


@fieldwise_init
struct _LoweredLine(Copyable, Movable):
    var text: String
    var mojo_line: Int
    var pass_tag: String


def _sanitize_mangle_part(s: String) -> String:
    var b = s.as_bytes()
    var out = String("")
    for i in range(len(b)):
        var c = b[i]
        if _is_ident_cont(c):
            out += chr(Int(c))
        elif c == UInt8(46):  # '.'
            out += "p"
        elif c == UInt8(45):  # '-'
            out += "m"
    if out.byte_length() == 0:
        return String("arg")
    return out


def _make_mangled_name(base_name: String, type_args: List[String]) -> String:
    var out = base_name
    for i in range(len(type_args)):
        out += "_" + _sanitize_mangle_part(type_args[i])
    return out


def _subst_ident(name: String, subst_keys: List[String], subst_vals: List[String]) -> String:
    for i in range(len(subst_keys)):
        if subst_keys[i] == name:
            return subst_vals[i]
    return name


def _subst_type_str(t_str: String, subst_keys: List[String], subst_vals: List[String]) -> String:
    if len(subst_keys) == 0:
        return t_str
    var toks = tokenize_mojo_shader(t_str)
    var out = String("")
    for i in range(len(toks)):
        var tk = toks[i].copy()
        if tk.kind == TOK_EOF or tk.kind == TOK_NEWLINE or tk.kind == TOK_INDENT or tk.kind == TOK_DEDENT:
            continue
        var txt = tk.text
        if tk.kind == TOK_IDENT:
            txt = _subst_ident(txt, subst_keys, subst_vals)
        if out.byte_length() > 0 and txt == ",":
            out += ", "
        elif out.byte_length() > 0 and txt != "[" and txt != "]" and txt != "(" and txt != ")" and not out.endswith("[") and not out.endswith("(") and not out.endswith(", "):
            out += txt
        else:
            out += txt
    return out


def _find_generic_fn_idx(name: String, raw_funcs: List[_RawMethodDef]) -> Int:
    for i in range(len(raw_funcs)):
        if raw_funcs[i].name == name and len(raw_funcs[i].generic_params) > 0:
            return i
    return -1


def _has_struct_method(struct_name: String, method_name: String, structs: List[AstStructDecl]) -> Bool:
    var si = _lookup_struct_idx(struct_name, structs)
    if si < 0:
        return False
    for j in range(len(structs[si].methods)):
        if structs[si].methods[j] == method_name:
            return True
    return False


def _resolve_comptime_arg(
    raw_arg: String,
    ct_names: List[String],
    ct_vals: List[String],
    subst_keys: List[String],
    subst_vals: List[String],
) -> String:
    var a = _strip_ws(raw_arg)
    a = _subst_ident(a, subst_keys, subst_vals)
    for i in range(len(ct_names)):
        if ct_names[i] == a:
            return ct_vals[i]
    return a


def _emit_rewritten_expr(
    pool: AstExprPool,
    idx: Int,
    replace_self: Bool,
    subst_keys: List[String],
    subst_vals: List[String],
    ct_names: List[String],
    ct_vals: List[String],
    structs: List[AstStructDecl],
    raw_funcs: List[_RawMethodDef],
    mut mono_jobs: List[_MonoJob],
    mut mono_seen: List[String],
) -> String:
    if idx < 0 or idx >= len(pool.nodes):
        return String("")

    var node = pool.nodes[idx].copy()

    if node.kind == EXPR_INT or node.kind == EXPR_FLOAT or node.kind == EXPR_BOOL:
        return node.text

    if node.kind == EXPR_IDENT:
        if replace_self and node.text == "self":
            return String("self_v")
        return _subst_ident(node.text, subst_keys, subst_vals)

    if node.kind == EXPR_PAREN:
        var inner = _emit_rewritten_expr(
            pool, node.lhs, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        return "(" + inner + ")"

    if node.kind == EXPR_UNARY:
        var inner = _emit_rewritten_expr(
            pool, node.lhs, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        if node.op == "not":
            return "not " + inner
        return node.op + inner

    if node.kind == EXPR_BINARY:
        var l_str = _emit_rewritten_expr(
            pool, node.lhs, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        var r_str = _emit_rewritten_expr(
            pool, node.rhs, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        return l_str + " " + node.op + " " + r_str

    if node.kind == EXPR_MEMBER:
        var base_str = _emit_rewritten_expr(
            pool, node.lhs, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        return base_str + "." + node.text

    if node.kind == EXPR_INDEX:
        var base_str = _emit_rewritten_expr(
            pool, node.lhs, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        var idx_str = _emit_rewritten_expr(
            pool, node.rhs, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        return base_str + "[" + idx_str + "]"

    if node.kind == EXPR_METHOD_CALL:
        var recv_str = _emit_rewritten_expr(
            pool, node.lhs, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        var recv_type = pool.nodes[node.lhs].inferred_type if (node.lhs >= 0 and node.lhs < len(pool.nodes)) else String("Unknown")
        var arg_strs = List[String]()
        for ai in range(len(node.args)):
            arg_strs.append(
                _emit_rewritten_expr(
                    pool, node.args[ai], replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
                )
            )
        if _has_struct_method(recv_type, node.text, structs):
            var hoisted = recv_type + "_" + node.text
            var call_s = hoisted + "(" + recv_str
            for ai in range(len(arg_strs)):
                call_s += ", " + arg_strs[ai]
            call_s += ")"
            return call_s
        var normal_s = recv_str + "." + node.text + "("
        for ai in range(len(arg_strs)):
            if ai > 0:
                normal_s += ", "
            normal_s += arg_strs[ai]
        normal_s += ")"
        return normal_s

    if node.kind == EXPR_GENERIC_CALL:
        var callee_name = String("")
        if node.lhs >= 0 and node.lhs < len(pool.nodes) and pool.nodes[node.lhs].kind == EXPR_IDENT:
            callee_name = pool.nodes[node.lhs].text
        var resolved_targs = List[String]()
        for ti in range(len(node.type_args)):
            resolved_targs.append(
                _resolve_comptime_arg(node.type_args[ti], ct_names, ct_vals, subst_keys, subst_vals)
            )
        var arg_strs = List[String]()
        for ai in range(len(node.args)):
            arg_strs.append(
                _emit_rewritten_expr(
                    pool, node.args[ai], replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
                )
            )
        var gidx = _find_generic_fn_idx(callee_name, raw_funcs)
        if gidx >= 0:
            var mangled = _make_mangled_name(callee_name, resolved_targs)
            var already = False
            for si in range(len(mono_seen)):
                if mono_seen[si] == mangled:
                    already = True
                    break
            if not already:
                mono_seen.append(mangled)
                mono_jobs.append(_MonoJob(gidx, resolved_targs.copy(), mangled))
            var out_s = mangled + "("
            for ai in range(len(arg_strs)):
                if ai > 0:
                    out_s += ", "
                out_s += arg_strs[ai]
            out_s += ")"
            return out_s
        # Non-generic parameterized call fallback (e.g., SIMD[DType.float32, 4](...))
        var fallback_s = callee_name + "["
        for ti in range(len(resolved_targs)):
            if ti > 0:
                fallback_s += ", "
            fallback_s += resolved_targs[ti]
        fallback_s += "]("
        for ai in range(len(arg_strs)):
            if ai > 0:
                fallback_s += ", "
            fallback_s += arg_strs[ai]
        fallback_s += ")"
        return fallback_s

    if node.kind == EXPR_CALL:
        var callee_str = _emit_rewritten_expr(
            pool, node.lhs, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        var out_s = callee_str + "("
        for ai in range(len(node.args)):
            if ai > 0:
                out_s += ", "
            out_s += _emit_rewritten_expr(
                pool, node.args[ai], replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
            )
        out_s += ")"
        return out_s

    return node.text


# ============================================================================
# 8. Token-Stream Helpers for Top-Level & Statement Parsing
# ============================================================================


def _find_line_end(tokens: List[ShaderToken], start: Int, limit: Int) -> Int:
    var p = start
    while p < limit and p < len(tokens):
        var k = tokens[p].kind
        if k == TOK_NEWLINE or k == TOK_EOF or k == TOK_DEDENT or k == TOK_INDENT:
            break
        p += 1
    return p


def _find_block_end(tokens: List[ShaderToken], indent_pos: Int, limit: Int) -> Int:
    """Given `indent_pos` pointing at `TOK_INDENT`, return the index just after its matching `TOK_DEDENT`."""
    var p = indent_pos
    var depth = 0
    while p < limit and p < len(tokens):
        var k = tokens[p].kind
        if k == TOK_INDENT:
            depth += 1
        elif k == TOK_DEDENT:
            depth -= 1
            if depth == 0:
                return p + 1
        elif k == TOK_EOF:
            return p
        p += 1
    return limit


def _render_token_range(tokens: List[ShaderToken], start: Int, end: Int) -> String:
    var out = String("")
    var prev_kind = 0
    var prev_txt = String("")
    for i in range(start, end):
        if i >= len(tokens):
            break
        var tk = tokens[i].copy()
        if tk.kind == TOK_NEWLINE or tk.kind == TOK_INDENT or tk.kind == TOK_DEDENT or tk.kind == TOK_EOF:
            continue
        var need_sp = False
        if out.byte_length() > 0:
            if tk.text == "," or tk.text == ")" or tk.text == "]" or tk.text == ":" or tk.text == ".":
                need_sp = False
            elif prev_txt == "(" or prev_txt == "[" or prev_txt == "." or prev_txt == "@":
                need_sp = False
            elif tk.text == "(" and (prev_kind == TOK_IDENT or prev_txt == "]"):
                need_sp = False
            elif tk.text == "[" and prev_kind == TOK_IDENT:
                need_sp = False
            elif prev_txt == ",":
                need_sp = True
            elif tk.kind == TOK_OP or prev_kind == TOK_OP:
                need_sp = True
            elif tk.text == "@":
                need_sp = True
            elif (prev_kind == TOK_IDENT or prev_kind == TOK_KEYWORD or prev_kind == TOK_INT or prev_kind == TOK_FLOAT) and (
                tk.kind == TOK_IDENT or tk.kind == TOK_KEYWORD or tk.kind == TOK_INT or tk.kind == TOK_FLOAT
            ):
                need_sp = True
        if need_sp:
            out += " "
        out += tk.text
        prev_kind = tk.kind
        prev_txt = tk.text
    return out


def _parse_type_and_attr(tokens: List[ShaderToken], start: Int, end: Int) -> Tuple[String, String]:
    """Parse `<Type> [@attr(...)]` from `tokens[start:end]`."""
    var at_pos = -1
    var depth = 0
    for i in range(start, end):
        var t = tokens[i].text
        if t == "(" or t == "[":
            depth += 1
        elif t == ")" or t == "]":
            if depth > 0:
                depth -= 1
        elif t == "@" and depth == 0:
            at_pos = i
            break
    if at_pos >= 0:
        var ty = _strip_ws(_render_token_range(tokens, start, at_pos))
        var at = _strip_ws(_render_token_range(tokens, at_pos, end))
        return (ty, at)
    return (_strip_ws(_render_token_range(tokens, start, end)), String(""))


def _parse_def_header(
    tokens: List[ShaderToken],
    def_pos: Int,
    line_end: Int,
    owner_struct: String,
    decorators: List[String],
) -> _RawMethodDef:
    """Parse `def name[K: Int](p0: T0 @attr, ...) -> RetType @attr:`."""
    var m = _RawMethodDef()
    m.owner_struct = owner_struct
    m.decorators = decorators.copy()
    m.line = tokens[def_pos].line
    m.end_line = tokens[def_pos].line

    var p = def_pos + 1
    if p < line_end and (tokens[p].kind == TOK_IDENT or tokens[p].kind == TOK_KEYWORD):
        m.name = tokens[p].text
        p += 1

    # Optional generic comptime params `[N: Int, M: Int]`
    if p < line_end and tokens[p].text == "[":
        p += 1
        var g_start = p
        var depth = 1
        while p < line_end and depth > 0:
            if tokens[p].text == "[":
                depth += 1
            elif tokens[p].text == "]":
                depth -= 1
                if depth == 0:
                    break
            p += 1
        var g_end = p
        if p < line_end and tokens[p].text == "]":
            p += 1
        # Split generic params by `,`
        var cur_s = g_start
        var k = g_start
        while k <= g_end:
            if k == g_end or tokens[k].text == ",":
                if cur_s < k:
                    var gname = tokens[cur_s].text
                    var gtype = String("Int32")
                    var colon_i = -1
                    for ci in range(cur_s, k):
                        if tokens[ci].text == ":":
                            colon_i = ci
                            break
                    if colon_i > cur_s and colon_i + 1 < k:
                        gtype = _normalize_type_name(_render_token_range(tokens, colon_i + 1, k))
                    m.generic_params.append(gname)
                    m.generic_param_types.append(gtype)
                cur_s = k + 1
            k += 1

    # Parameter list `(...)`
    if p < line_end and tokens[p].text == "(":
        p += 1
        var p_start = p
        var depth = 1
        while p < line_end and depth > 0:
            if tokens[p].text == "(":
                depth += 1
            elif tokens[p].text == ")":
                depth -= 1
                if depth == 0:
                    break
            p += 1
        var p_end = p
        if p < line_end and tokens[p].text == ")":
            p += 1
        # Split params by top-level `,`
        var seg_s = p_start
        var nested = 0
        var k = p_start
        while k <= p_end:
            var is_sep = False
            if k == p_end:
                is_sep = True
            else:
                var tk_t = tokens[k].text
                if tk_t == "(" or tk_t == "[":
                    nested += 1
                elif tk_t == ")" or tk_t == "]":
                    if nested > 0:
                        nested -= 1
                elif tk_t == "," and nested == 0:
                    is_sep = True
            if is_sep:
                if seg_s < k:
                    # Skip optional `mut` / `var` / `out` modifier on param
                    var ps = seg_s
                    if tokens[ps].text == "mut" or tokens[ps].text == "var" or tokens[ps].text == "out":
                        ps += 1
                    if ps < k:
                        var pname = tokens[ps].text
                        var pline = tokens[ps].line
                        var ptype = String("")
                        var pattr = String("")
                        var colon_i = -1
                        var cn = 0
                        for ci in range(ps + 1, k):
                            if tokens[ci].text == "(" or tokens[ci].text == "[":
                                cn += 1
                            elif tokens[ci].text == ")" or tokens[ci].text == "]":
                                if cn > 0:
                                    cn -= 1
                            elif tokens[ci].text == ":" and cn == 0:
                                colon_i = ci
                                break
                        if colon_i >= 0:
                            var ta = _parse_type_and_attr(tokens, colon_i + 1, k)
                            ptype = ta[0]
                            pattr = ta[1]
                        elif pname == "self" and owner_struct.byte_length() > 0:
                            ptype = owner_struct
                        m.params.append(AstField(pname, ptype, pattr, pline))
                seg_s = k + 1
            k += 1

    # Optional return type `-> RetType [@attr]` before trailing `:`
    var hdr_end = line_end
    if hdr_end > p and tokens[hdr_end - 1].text == ":":
        hdr_end -= 1
    if p < hdr_end and tokens[p].text == "->":
        var rta = _parse_type_and_attr(tokens, p + 1, hdr_end)
        m.return_type = rta[0]
        m.return_attr = rta[1]

    return m^


def _format_func_signature(
    fn_name: String,
    params: List[AstField],
    return_type: String,
    return_attr: String,
    subst_keys: List[String],
    subst_vals: List[String],
    is_hoisted_method: Bool,
    owner_struct: String,
) -> String:
    var sig = "def " + fn_name + "("
    var first = True
    for i in range(len(params)):
        var prm = params[i].copy()
        var pname = prm.name
        var ptype = _subst_type_str(prm.type_name, subst_keys, subst_vals)
        if is_hoisted_method and i == 0 and pname == "self":
            pname = String("self_v")
            if ptype.byte_length() == 0:
                ptype = owner_struct
        if not first:
            sig += ", "
        first = False
        sig += pname
        if ptype.byte_length() > 0:
            sig += ": " + ptype
        if prm.attr.byte_length() > 0:
            sig += " " + prm.attr
    sig += ")"
    var rt = _subst_type_str(return_type, subst_keys, subst_vals)
    if rt.byte_length() > 0:
        sig += " -> " + rt
        if return_attr.byte_length() > 0:
            sig += " " + return_attr
    sig += ":"
    return sig


def _find_top_level_assign(tokens: List[ShaderToken], start: Int, end: Int) -> Int:
    """Find top-level `=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=` in `[start, end)`."""
    var depth = 0
    for i in range(start, end):
        var t = tokens[i].text
        if t == "(" or t == "[" or t == "{":
            depth += 1
        elif t == ")" or t == "]" or t == "}":
            if depth > 0:
                depth -= 1
        elif depth == 0 and tokens[i].kind == TOK_OP:
            if (
                t == "="
                or t == "+="
                or t == "-="
                or t == "*="
                or t == "/="
                or t == "%="
                or t == "&="
                or t == "|="
                or t == "^="
            ):
                return i
    return -1


def _find_top_level_colon(tokens: List[ShaderToken], start: Int, end: Int) -> Int:
    var depth = 0
    for i in range(start, end):
        var t = tokens[i].text
        if t == "(" or t == "[" or t == "{":
            depth += 1
        elif t == ")" or t == "]" or t == "}":
            if depth > 0:
                depth -= 1
        elif depth == 0 and t == ":":
            return i
    return -1


def _lower_and_check_body(
    tokens: List[ShaderToken],
    body_start: Int,
    body_end: Int,
    base_indent: Int,
    expected_ret: String,
    replace_self: Bool,
    subst_keys: List[String],
    subst_vals: List[String],
    ct_names: List[String],
    ct_vals: List[String],
    mut var_names: List[String],
    mut var_types: List[String],
    structs: List[AstStructDecl],
    functions: List[AstFuncDecl],
    raw_funcs: List[_RawMethodDef],
    mut mono_jobs: List[_MonoJob],
    mut mono_seen: List[String],
    mut errors: List[String],
    mut out_lines: List[_LoweredLine],
    pass_tag: String,
):
    """Walk a function/method body token range, type-checking and lowering each statement."""
    var p = body_start
    var cur_indent = base_indent
    var scope_marks = List[Int]()
    scope_marks.append(len(var_names))

    while p < body_end and p < len(tokens):
        var k = tokens[p].kind
        if k == TOK_EOF:
            break
        if k == TOK_NEWLINE:
            p += 1
            continue
        if k == TOK_INDENT:
            cur_indent += 4
            scope_marks.append(len(var_names))
            p += 1
            continue
        if k == TOK_DEDENT:
            if cur_indent > base_indent:
                cur_indent -= 4
            if len(scope_marks) > 1:
                var mark = scope_marks.pop()
                while len(var_names) > mark:
                    _ = var_names.pop()
                    _ = var_types.pop()
            p += 1
            continue

        var line_end = _find_line_end(tokens, p, body_end)
        var stmt_line = tokens[p].line
        var indent_str = _repeat_spaces(cur_indent)
        var first_t = tokens[p].text

        # `pass`, `break`, `continue`
        if first_t == "pass" or first_t == "break" or first_t == "continue":
            out_lines.append(_LoweredLine(indent_str + first_t, stmt_line, pass_tag))
            p = line_end
            continue

        # `else:`
        if first_t == "else":
            out_lines.append(_LoweredLine(indent_str + "else:", stmt_line, pass_tag))
            p = line_end
            continue

        # `if cond:` / `elif cond:` / `while cond:`
        if first_t == "if" or first_t == "elif" or first_t == "while":
            var cond_end = line_end
            if cond_end > p + 1 and tokens[cond_end - 1].text == ":":
                cond_end -= 1
            var ep = _ExprParser(tokens, p + 1, cond_end)
            var root = ep.parse_expr()
            _ = _infer_expr_node(ep.pool, root, String("Bool"), var_names, var_types, structs, functions, errors)
            var cond_s = _emit_rewritten_expr(
                ep.pool, root, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
            )
            out_lines.append(_LoweredLine(indent_str + first_t + " " + cond_s + ":", stmt_line, pass_tag))
            p = line_end
            continue

        # `for x in iter:` or `comptime for x in iter:`
        if first_t == "for" or (first_t == "comptime" and p + 1 < line_end and tokens[p + 1].text == "for"):
            var is_ct_for = (first_t == "comptime")
            var kw_pos = p + 1 if is_ct_for else p
            var loop_var = tokens[kw_pos + 1].text if kw_pos + 1 < line_end else String("_i")
            var in_pos = kw_pos + 2
            var iter_end = line_end
            if iter_end > in_pos + 1 and tokens[iter_end - 1].text == ":":
                iter_end -= 1
            var ep = _ExprParser(tokens, in_pos + 1, iter_end)
            var root = ep.parse_expr()
            _ = _infer_expr_node(ep.pool, root, String("Int32"), var_names, var_types, structs, functions, errors)
            var iter_s = _emit_rewritten_expr(
                ep.pool, root, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
            )
            var_names.append(loop_var)
            var_types.append(String("Int32"))
            var prefix = "comptime for " if is_ct_for else "for "
            out_lines.append(_LoweredLine(indent_str + prefix + loop_var + " in " + iter_s + ":", stmt_line, pass_tag))
            p = line_end
            continue

        # `return [expr]`
        if first_t == "return":
            if p + 1 >= line_end:
                out_lines.append(_LoweredLine(indent_str + "return", stmt_line, pass_tag))
            else:
                var ep = _ExprParser(tokens, p + 1, line_end)
                var root = ep.parse_expr()
                var ret_t = _infer_expr_node(
                    ep.pool, root, expected_ret, var_names, var_types, structs, functions, errors
                )
                if expected_ret.byte_length() > 0 and expected_ret != "Void":
                    if not _types_compatible(expected_ret, ret_t):
                        errors.append(
                            "Line "
                            + String(stmt_line)
                            + ": Return type mismatch: expected '"
                            + _normalize_type_name(expected_ret)
                            + "', got '"
                            + ret_t
                            + "'"
                        )
                var ret_s = _emit_rewritten_expr(
                    ep.pool, root, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
                )
                out_lines.append(_LoweredLine(indent_str + "return " + ret_s, stmt_line, pass_tag))
            p = line_end
            continue

        # `var name[: Type] [= expr]` or `comptime name[: Type] = expr`
        if first_t == "var" or first_t == "comptime" or first_t == "let":
            var vname = tokens[p + 1].text if p + 1 < line_end else String("_tmp")
            var eq_pos = _find_top_level_assign(tokens, p + 2, line_end)
            var colon_end = eq_pos if eq_pos >= 0 else line_end
            var colon_pos = _find_top_level_colon(tokens, p + 2, colon_end)
            var decl_type = String("")
            if colon_pos >= 0:
                decl_type = _subst_type_str(
                    _strip_ws(_render_token_range(tokens, colon_pos + 1, colon_end)),
                    subst_keys,
                    subst_vals,
                )
            var inferred_t = _normalize_type_name(decl_type) if decl_type.byte_length() > 0 else String("Unknown")
            var rhs_s = String("")
            if eq_pos >= 0 and eq_pos + 1 < line_end:
                var ep = _ExprParser(tokens, eq_pos + 1, line_end)
                var root = ep.parse_expr()
                var rhs_t = _infer_expr_node(
                    ep.pool, root, inferred_t, var_names, var_types, structs, functions, errors
                )
                if decl_type.byte_length() > 0:
                    if not _types_compatible(decl_type, rhs_t):
                        errors.append(
                            "Line "
                            + String(stmt_line)
                            + ": Type mismatch in declaration of '"
                            + vname
                            + "': expected '"
                            + _normalize_type_name(decl_type)
                            + "', got '"
                            + rhs_t
                            + "'"
                        )
                else:
                    inferred_t = rhs_t
                rhs_s = _emit_rewritten_expr(
                    ep.pool, root, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
                )
            var_names.append(vname)
            var_types.append(inferred_t)

            var out_stmt = indent_str + first_t + " " + vname
            if decl_type.byte_length() > 0:
                out_stmt += ": " + decl_type
            if eq_pos >= 0:
                out_stmt += " = " + rhs_s
            out_lines.append(_LoweredLine(out_stmt, stmt_line, pass_tag))
            p = line_end
            continue

        # Assignment / Compound Assignment `lhs op= rhs`
        var asgn_pos = _find_top_level_assign(tokens, p, line_end)
        if asgn_pos > p:
            var asgn_op = tokens[asgn_pos].text
            var ep_lhs = _ExprParser(tokens, p, asgn_pos)
            var lhs_root = ep_lhs.parse_expr()
            var lhs_t = _infer_expr_node(
                ep_lhs.pool, lhs_root, String("Unknown"), var_names, var_types, structs, functions, errors
            )
            var ep_rhs = _ExprParser(tokens, asgn_pos + 1, line_end)
            var rhs_root = ep_rhs.parse_expr()
            var rhs_t = _infer_expr_node(
                ep_rhs.pool, rhs_root, lhs_t, var_names, var_types, structs, functions, errors
            )
            if asgn_op == "=":
                if not _types_compatible(lhs_t, rhs_t):
                    errors.append(
                        "Line "
                        + String(stmt_line)
                        + ": Type mismatch in assignment: cannot assign '"
                        + rhs_t
                        + "' to '"
                        + lhs_t
                        + "'"
                    )
            else:
                # Allow vector op= scalar (e.g. col *= 0.5)
                var ok_comp = _types_compatible(lhs_t, rhs_t) or (
                    _vec_dim(lhs_t) > 0 and rhs_t == _vec_scalar_type(lhs_t)
                )
                if not ok_comp:
                    errors.append(
                        "Line "
                        + String(stmt_line)
                        + ": Type mismatch in compound assignment '"
                        + asgn_op
                        + "': lhs '"
                        + lhs_t
                        + "', rhs '"
                        + rhs_t
                        + "'"
                    )
            var lhs_s = _emit_rewritten_expr(
                ep_lhs.pool, lhs_root, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
            )
            var rhs_s = _emit_rewritten_expr(
                ep_rhs.pool, rhs_root, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
            )
            out_lines.append(_LoweredLine(indent_str + lhs_s + " " + asgn_op + " " + rhs_s, stmt_line, pass_tag))
            p = line_end
            continue

        # Bare expression statement (e.g. `workgroup_barrier()` or `mat.update()`)
        var ep_stmt = _ExprParser(tokens, p, line_end)
        var s_root = ep_stmt.parse_expr()
        _ = _infer_expr_node(
            ep_stmt.pool, s_root, String("Unknown"), var_names, var_types, structs, functions, errors
        )
        var s_str = _emit_rewritten_expr(
            ep_stmt.pool, s_root, replace_self, subst_keys, subst_vals, ct_names, ct_vals, structs, raw_funcs, mono_jobs, mono_seen
        )
        out_lines.append(_LoweredLine(indent_str + s_str, stmt_line, pass_tag))
        p = line_end


# ============================================================================
# 9. Circular Struct Dependency Validator (3-Color DFS)
# ============================================================================


def _dfs_struct_cycle(
    u: Int,
    structs: List[AstStructDecl],
    mut color: List[Int],
    mut errors: List[String],
):
    color[u] = 1  # visiting (on recursion stack)
    for fi in range(len(structs[u].fields)):
        var raw_ft = _normalize_type_name(structs[u].fields[fi].type_name)
        var elem_ft = _extract_array_elem_type(raw_ft)
        var target_t = elem_ft if elem_ft.byte_length() > 0 else raw_ft
        var v = _lookup_struct_idx(target_t, structs)
        if v >= 0:
            if color[v] == 1:
                errors.append(
                    "Line "
                    + String(structs[u].fields[fi].line)
                    + ": Circular struct recursion detected between '"
                    + structs[u].name
                    + "' and '"
                    + structs[v].name
                    + "'"
                )
            elif color[v] == 0:
                _dfs_struct_cycle(v, structs, color, errors)
    color[u] = 2  # finished


# ============================================================================
# 10. Main Frontend Driver: `parse_and_typecheck_mojo_shader`
# ============================================================================


def parse_and_typecheck_mojo_shader(src: String) -> ShaderAstModule:
    """Lex, parse into typed AST, validate nested structs, lower struct methods & generics,
    type-check bidirectionally, and emit clean `lowered_mojo` + `source_map`."""
    var mod = ShaderAstModule()
    var tokens = tokenize_mojo_shader(src)
    mod.tokens_count = len(tokens)

    var ct_names = List[String]()
    var ct_vals = List[String]()
    var global_var_names = List[String]()
    var global_var_types = List[String]()
    var comptime_lines = List[_LoweredLine]()
    var global_lines = List[_LoweredLine]()

    var raw_methods = List[_RawMethodDef]()
    var raw_funcs = List[_RawMethodDef]()

    # Track ordering of top-level structs and functions for clean lowered_mojo emission
    var pending_decs = List[String]()
    var pending_dec_lines = List[Int]()

    var p = 0
    var n = len(tokens)

    # ------------------------------------------------------------------
    # Pass 1: Top-Level Recursive-Descent Parsing
    # ------------------------------------------------------------------
    while p < n:
        var tk = tokens[p].copy()
        if tk.kind == TOK_EOF:
            break
        if tk.kind == TOK_NEWLINE or tk.kind == TOK_INDENT or tk.kind == TOK_DEDENT:
            p += 1
            continue

        var line_end = _find_line_end(tokens, p, n)

        # Decorator line `@vertex`, `@fragment`, `@compute(64, 1, 1)`, `@uniform(0, 0)`, ...
        if tk.text == "@":
            pending_decs.append(_render_token_range(tokens, p, line_end))
            pending_dec_lines.append(tk.line)
            p = line_end
            continue

        # Module-level `comptime NAME[: Type] = value`
        if tk.text == "comptime" and (p + 1 >= line_end or tokens[p + 1].text != "for"):
            var cname = tokens[p + 1].text if p + 1 < line_end else String("")
            var eq_pos = _find_top_level_assign(tokens, p + 2, line_end)
            var col_end = eq_pos if eq_pos >= 0 else line_end
            var col_pos = _find_top_level_colon(tokens, p + 2, col_end)
            var ctype = String("Int32")
            if col_pos >= 0:
                ctype = _normalize_type_name(_render_token_range(tokens, col_pos + 1, col_end))
            if eq_pos >= 0 and eq_pos + 1 < line_end:
                var cval = _strip_ws(_render_token_range(tokens, eq_pos + 1, line_end))
                ct_names.append(cname)
                ct_vals.append(cval)
                if col_pos < 0:
                    if cval == "True" or cval == "False":
                        ctype = String("Bool")
                    elif tokens[eq_pos + 1].kind == TOK_FLOAT:
                        ctype = String("Float32")
            if cname.byte_length() > 0:
                global_var_names.append(cname)
                global_var_types.append(ctype)
            comptime_lines.append(_LoweredLine(_render_token_range(tokens, p, line_end), tk.line, String("comptime")))
            pending_decs.clear()
            pending_dec_lines.clear()
            p = line_end
            continue

        # Module-level `var name: Type [= expr]` (uniform, storage, texture, sampler, workgroup)
        if tk.text == "var":
            for di in range(len(pending_decs)):
                global_lines.append(_LoweredLine(pending_decs[di], pending_dec_lines[di], String("decorator")))
            var gname = tokens[p + 1].text if p + 1 < line_end else String("")
            var eq_pos = _find_top_level_assign(tokens, p + 2, line_end)
            var col_end = eq_pos if eq_pos >= 0 else line_end
            var col_pos = _find_top_level_colon(tokens, p + 2, col_end)
            var gtype = String("Unknown")
            if col_pos >= 0:
                gtype = _normalize_type_name(_render_token_range(tokens, col_pos + 1, col_end))
            if gname.byte_length() > 0:
                global_var_names.append(gname)
                global_var_types.append(gtype)
            global_lines.append(_LoweredLine(_render_token_range(tokens, p, line_end), tk.line, String("global")))
            pending_decs.clear()
            pending_dec_lines.clear()
            p = line_end
            continue

        # `struct Name:`
        if tk.text == "struct":
            var st = AstStructDecl()
            st.line = tk.line
            if p + 1 < line_end:
                st.name = tokens[p + 1].text
            pending_decs.clear()
            pending_dec_lines.clear()
            p = line_end
            while p < n and tokens[p].kind == TOK_NEWLINE:
                p += 1
            if p < n and tokens[p].kind == TOK_INDENT:
                var blk_end = _find_block_end(tokens, p, n)
                var bp = p + 1
                var m_decs = List[String]()
                while bp < blk_end:
                    var btk = tokens[bp].copy()
                    if btk.kind == TOK_NEWLINE or btk.kind == TOK_DEDENT:
                        bp += 1
                        continue
                    var fl_end = _find_line_end(tokens, bp, blk_end)
                    if btk.text == "@":
                        m_decs.append(_render_token_range(tokens, bp, fl_end))
                        bp = fl_end
                        continue
                    if btk.text == "def":
                        var mdef = _parse_def_header(tokens, bp, fl_end, st.name, m_decs)
                        m_decs.clear()
                        bp = fl_end
                        while bp < blk_end and tokens[bp].kind == TOK_NEWLINE:
                            bp += 1
                        if bp < blk_end and tokens[bp].kind == TOK_INDENT:
                            var m_end = _find_block_end(tokens, bp, blk_end)
                            mdef.body_start = bp + 1
                            mdef.body_end = m_end - 1
                            if mdef.body_end > mdef.body_start:
                                mdef.end_line = tokens[mdef.body_end - 1].line
                            bp = m_end
                        st.methods.append(mdef.name)
                        var fdecl = AstFuncDecl()
                        fdecl.name = mdef.name
                        fdecl.owner_struct = st.name
                        fdecl.generic_params = mdef.generic_params.copy()
                        fdecl.params = mdef.params.copy()
                        fdecl.return_type = mdef.return_type
                        fdecl.line = mdef.line
                        fdecl.end_line = mdef.end_line
                        mod.functions.append(fdecl^)
                        raw_methods.append(mdef^)
                        continue
                    # Field declaration: `[var] field_name: Type [@attr]`
                    var fp = bp
                    if tokens[fp].text == "var":
                        fp += 1
                    var col_pos = _find_top_level_colon(tokens, fp, fl_end)
                    if col_pos > fp:
                        var fname = tokens[fp].text
                        var fta = _parse_type_and_attr(tokens, col_pos + 1, fl_end)
                        st.fields.append(AstField(fname, fta[0], fta[1], btk.line))
                    m_decs.clear()
                    bp = fl_end
                p = blk_end
            mod.structs.append(st^)
            continue

        # Top-level `def func_name[...](...) -> ...:`
        if tk.text == "def":
            var fdef = _parse_def_header(tokens, p, line_end, String(""), pending_decs)
            pending_decs.clear()
            pending_dec_lines.clear()
            p = line_end
            while p < n and tokens[p].kind == TOK_NEWLINE:
                p += 1
            if p < n and tokens[p].kind == TOK_INDENT:
                var blk_end = _find_block_end(tokens, p, n)
                fdef.body_start = p + 1
                fdef.body_end = blk_end - 1
                if fdef.body_end > fdef.body_start:
                    fdef.end_line = tokens[fdef.body_end - 1].line
                p = blk_end
            var fdecl = AstFuncDecl()
            fdecl.name = fdef.name
            fdecl.owner_struct = String("")
            fdecl.generic_params = fdef.generic_params.copy()
            fdecl.params = fdef.params.copy()
            fdecl.return_type = fdef.return_type
            fdecl.line = fdef.line
            fdecl.end_line = fdef.end_line
            mod.functions.append(fdecl^)
            raw_funcs.append(fdef^)
            continue

        # Other top-level line: preserve and advance
        global_lines.append(_LoweredLine(_render_token_range(tokens, p, line_end), tk.line, String("top")))
        pending_decs.clear()
        pending_dec_lines.clear()
        p = line_end

    # ------------------------------------------------------------------
    # Pass 2: Nested Structs Detection & Circular Recursion Validation
    # ------------------------------------------------------------------
    for si in range(len(mod.structs)):
        for fi in range(len(mod.structs[si].fields)):
            var ft_raw = _normalize_type_name(mod.structs[si].fields[fi].type_name)
            var ft_elem = _extract_array_elem_type(ft_raw)
            var target_t = ft_elem if ft_elem.byte_length() > 0 else ft_raw
            if _lookup_struct_idx(target_t, mod.structs) >= 0:
                mod.structs[si].has_nested_struct = True
                mod.nested_structs_found += 1

    var color = List[Int]()
    for _ in range(len(mod.structs)):
        color.append(0)
    for si in range(len(mod.structs)):
        if color[si] == 0:
            _dfs_struct_cycle(si, mod.structs, color, mod.type_errors)

    # ------------------------------------------------------------------
    # Pass 3: Emit Lowered Globals, Structs, Hoisted Struct Methods & Functions
    # ------------------------------------------------------------------
    var lowered_lines = List[_LoweredLine]()

    # 3a. Module-level comptime constants (before structs & bindings that may reference them)
    for ci in range(len(comptime_lines)):
        lowered_lines.append(comptime_lines[ci].copy())
    if len(comptime_lines) > 0:
        lowered_lines.append(
            _LoweredLine(String(""), comptime_lines[len(comptime_lines) - 1].mojo_line, String("blank"))
        )

    # 3b. Struct definitions (fields only — methods stripped & hoisted below)
    for si in range(len(mod.structs)):
        var st = mod.structs[si].copy()
        lowered_lines.append(_LoweredLine("struct " + st.name + ":", st.line, String("struct")))
        for fi in range(len(st.fields)):
            var fld = st.fields[fi].copy()
            var fline = "    " + fld.name + ": " + fld.type_name
            if fld.attr.byte_length() > 0:
                fline += " " + fld.attr
            lowered_lines.append(_LoweredLine(fline, fld.line, String("field")))
        lowered_lines.append(_LoweredLine(String(""), st.line, String("blank")))

    # 3c. Module-level bindings & globals (@uniform, @storage, @texture, @sampler, @workgroup)
    for gi in range(len(global_lines)):
        lowered_lines.append(global_lines[gi].copy())
    if len(global_lines) > 0:
        lowered_lines.append(_LoweredLine(String(""), global_lines[len(global_lines) - 1].mojo_line, String("blank")))

    var mono_jobs = List[_MonoJob]()
    var mono_seen = List[String]()
    var empty_keys = List[String]()
    var empty_vals = List[String]()

    # 3c. Hoist all struct methods into top-level `def Struct_method(self_v: Struct, ...):`
    for mi in range(len(raw_methods)):
        var mdef = raw_methods[mi].copy()
        var hoisted_name = mdef.owner_struct + "_" + mdef.name
        var sig = _format_func_signature(
            hoisted_name,
            mdef.params,
            mdef.return_type,
            mdef.return_attr,
            empty_keys,
            empty_vals,
            True,
            mdef.owner_struct,
        )
        lowered_lines.append(_LoweredLine(sig, mdef.line, String("method_hoist")))

        var vnames = global_var_names.copy()
        var vtypes = global_var_types.copy()
        for pi in range(len(mdef.params)):
            var prm = mdef.params[pi].copy()
            if pi == 0 and prm.name == "self":
                vnames.append(String("self"))
                vtypes.append(mdef.owner_struct)
                vnames.append(String("self_v"))
                vtypes.append(mdef.owner_struct)
            else:
                vnames.append(prm.name)
                vtypes.append(_normalize_type_name(prm.type_name))

        _lower_and_check_body(
            tokens,
            mdef.body_start,
            mdef.body_end,
            4,
            mdef.return_type,
            True,
            empty_keys,
            empty_vals,
            ct_names,
            ct_vals,
            vnames,
            vtypes,
            mod.structs,
            mod.functions,
            raw_funcs,
            mono_jobs,
            mono_seen,
            mod.type_errors,
            lowered_lines,
            String("method_body"),
        )
        lowered_lines.append(_LoweredLine(String(""), mdef.end_line, String("blank")))
        mod.methods_lowered += 1

    # 3d. Lower non-generic top-level functions first into a staging buffer so monomorphized
    #     generic specializations can be emitted BEFORE their callers in `lowered_mojo`!
    var fn_lines = List[_LoweredLine]()
    for fi in range(len(raw_funcs)):
        var fdef = raw_funcs[fi].copy()
        if len(fdef.generic_params) > 0:
            # Template function: skipped here; concrete specializations emitted in Pass 4
            continue

        for di in range(len(fdef.decorators)):
            fn_lines.append(_LoweredLine(fdef.decorators[di], fdef.line, String("decorator")))
        var sig = _format_func_signature(
            fdef.name,
            fdef.params,
            fdef.return_type,
            fdef.return_attr,
            empty_keys,
            empty_vals,
            False,
            String(""),
        )
        fn_lines.append(_LoweredLine(sig, fdef.line, String("func")))

        var vnames = global_var_names.copy()
        var vtypes = global_var_types.copy()
        for pi in range(len(fdef.params)):
            vnames.append(fdef.params[pi].name)
            vtypes.append(_normalize_type_name(fdef.params[pi].type_name))

        _lower_and_check_body(
            tokens,
            fdef.body_start,
            fdef.body_end,
            4,
            fdef.return_type,
            False,
            empty_keys,
            empty_vals,
            ct_names,
            ct_vals,
            vnames,
            vtypes,
            mod.structs,
            mod.functions,
            raw_funcs,
            mono_jobs,
            mono_seen,
            mod.type_errors,
            fn_lines,
            String("stmt"),
        )
        fn_lines.append(_LoweredLine(String(""), fdef.end_line, String("blank")))

    # ------------------------------------------------------------------
    # Pass 4: Drain Generic Comptime Monomorphization Worklist
    # ------------------------------------------------------------------
    var job_cursor = 0
    while job_cursor < len(mono_jobs):
        var job = mono_jobs[job_cursor].copy()
        job_cursor += 1
        var gdef = raw_funcs[job.fn_idx].copy()

        var s_keys = gdef.generic_params.copy()
        var s_vals = List[String]()
        for ki in range(len(s_keys)):
            if ki < len(job.type_args):
                s_vals.append(job.type_args[ki])
            else:
                s_vals.append(String("0"))

        var sig = _format_func_signature(
            job.mangled_name,
            gdef.params,
            gdef.return_type,
            gdef.return_attr,
            s_keys,
            s_vals,
            False,
            String(""),
        )
        lowered_lines.append(_LoweredLine(sig, gdef.line, String("monomorph")))

        var vnames = global_var_names.copy()
        var vtypes = global_var_types.copy()
        for ki in range(len(gdef.generic_params)):
            vnames.append(gdef.generic_params[ki])
            var gty = gdef.generic_param_types[ki] if ki < len(gdef.generic_param_types) else String("Int32")
            vtypes.append(gty)
        for pi in range(len(gdef.params)):
            vnames.append(gdef.params[pi].name)
            vtypes.append(_normalize_type_name(_subst_type_str(gdef.params[pi].type_name, s_keys, s_vals)))

        _lower_and_check_body(
            tokens,
            gdef.body_start,
            gdef.body_end,
            4,
            _subst_type_str(gdef.return_type, s_keys, s_vals),
            False,
            s_keys,
            s_vals,
            ct_names,
            ct_vals,
            vnames,
            vtypes,
            mod.structs,
            mod.functions,
            raw_funcs,
            mono_jobs,
            mono_seen,
            mod.type_errors,
            lowered_lines,
            String("monomorph_body"),
        )
        lowered_lines.append(_LoweredLine(String(""), gdef.end_line, String("blank")))
        mod.generics_monomorphized += 1

    # Append top-level non-generic functions after monomorphized definitions
    for li in range(len(fn_lines)):
        lowered_lines.append(fn_lines[li].copy())

    # ------------------------------------------------------------------
    # Pass 5: Assemble `lowered_mojo` and initial `source_map`
    # ------------------------------------------------------------------
    var out_src = String("")
    for li in range(len(lowered_lines)):
        var lno = li + 1
        out_src += lowered_lines[li].text + "\n"
        if lowered_lines[li].text.byte_length() > 0:
            mod.source_map.append(
                SourceMapEntry(lno, lowered_lines[li].mojo_line, lowered_lines[li].pass_tag)
            )
    mod.lowered_mojo = out_src
    mod.ok = len(mod.type_errors) == 0
    return mod^


# ============================================================================
# 11. Mojo <-> WGSL Source Map Builders
# ============================================================================


@fieldwise_init
struct _SourceAnchor(Copyable, Movable):
    var kind: String
    var key: String
    var mojo_line: Int


def _extract_ident_after(s: String, prefix: String) -> String:
    var b = s.as_bytes()
    var pb = prefix.as_bytes()
    if len(b) < len(pb):
        return String("")
    for i in range(len(pb)):
        if b[i] != pb[i]:
            return String("")
    var p = len(pb)
    while p < len(b) and (b[p] == UInt8(32) or b[p] == UInt8(9)):
        p += 1
    var out = String("")
    while p < len(b) and _is_ident_cont(b[p]):
        out += chr(Int(b[p]))
        p += 1
    return out


def _extract_leading_ident(s: String) -> String:
    var b = s.as_bytes()
    var p = 0
    while p < len(b) and (b[p] == UInt8(32) or b[p] == UInt8(9)):
        p += 1
    var out = String("")
    while p < len(b) and _is_ident_cont(b[p]):
        out += chr(Int(b[p]))
        p += 1
    return out


def _find_anchor_line(anchors: List[_SourceAnchor], kind: String, key: String) -> Int:
    for i in range(len(anchors)):
        if anchors[i].kind == kind and anchors[i].key == key:
            return anchors[i].mojo_line
    return -1


def _find_func_anchor_line(anchors: List[_SourceAnchor], wgsl_fn: String) -> Int:
    # 1. Exact function match
    var exact = _find_anchor_line(anchors, String("fn"), wgsl_fn)
    if exact > 0:
        return exact
    # 2. Hoisted struct method `Struct_method` -> `method:Struct_method`
    var meth = _find_anchor_line(anchors, String("method"), wgsl_fn)
    if meth > 0:
        return meth
    # 3. Monomorphized generic `foo_4` -> prefix match against `fn` anchor `foo`
    for i in range(len(anchors)):
        if anchors[i].kind == "fn" and wgsl_fn.startswith(anchors[i].key + "_"):
            return anchors[i].mojo_line
    return -1


def build_source_map(mojo_src: String, wgsl_src: String) -> List[SourceMapEntry]:
    """Build a line-accurate Mojo <-> WGSL source map correlating structs, fields, bindings,
    functions (including hoisted methods & monomorphized generics), control flow, and statements."""
    var entries = List[SourceMapEntry]()
    var anchors = List[_SourceAnchor]()

    # Index Mojo source lines
    var m_lines = _split_lines_raw(mojo_src)
    var cur_struct = String("")
    var cur_fn = String("")

    for i in range(len(m_lines)):
        var raw = m_lines[i]
        var trimmed = _strip_ws(raw)
        var lno = i + 1
        if trimmed.byte_length() == 0 or trimmed.startswith("#"):
            continue
        var ind = 0
        var rb = raw.as_bytes()
        while ind < len(rb) and (rb[ind] == UInt8(32) or rb[ind] == UInt8(9)):
            ind += 1

        if ind == 0:
            cur_struct = String("")
            cur_fn = String("")
            if trimmed.startswith("struct "):
                var sname = _extract_ident_after(trimmed, String("struct "))
                cur_struct = sname
                anchors.append(_SourceAnchor(String("struct"), sname, lno))
            elif trimmed.startswith("def "):
                var fname = _extract_ident_after(trimmed, String("def "))
                cur_fn = fname
                anchors.append(_SourceAnchor(String("fn"), fname, lno))
            elif trimmed.startswith("var "):
                var vname = _extract_ident_after(trimmed, String("var "))
                anchors.append(_SourceAnchor(String("bind"), vname, lno))
            elif trimmed.startswith("comptime "):
                var cname = _extract_ident_after(trimmed, String("comptime "))
                anchors.append(_SourceAnchor(String("const"), cname, lno))
        else:
            if cur_struct.byte_length() > 0 and trimmed.startswith("def "):
                var mname = _extract_ident_after(trimmed, String("def "))
                var hoisted = cur_struct + "_" + mname
                cur_fn = hoisted
                anchors.append(_SourceAnchor(String("method"), hoisted, lno))
            elif cur_struct.byte_length() > 0 and cur_fn.byte_length() == 0:
                var f_trimmed = trimmed
                if f_trimmed.startswith("var "):
                    f_trimmed = _strip_ws(_slice_str(f_trimmed, 4, f_trimmed.byte_length()))
                var fld_name = _extract_leading_ident(f_trimmed)
                if fld_name.byte_length() > 0:
                    anchors.append(_SourceAnchor(String("field"), cur_struct + "." + fld_name, lno))
            elif cur_fn.byte_length() > 0:
                if trimmed.startswith("var "):
                    var vname = _extract_ident_after(trimmed, String("var "))
                    anchors.append(_SourceAnchor(String("stmt"), cur_fn + ":" + vname, lno))
                elif trimmed.startswith("return"):
                    anchors.append(_SourceAnchor(String("return"), cur_fn, lno))
                elif trimmed.startswith("for ") or trimmed.startswith("comptime for "):
                    anchors.append(_SourceAnchor(String("for"), cur_fn, lno))
                elif trimmed.startswith("while "):
                    anchors.append(_SourceAnchor(String("while"), cur_fn, lno))
                elif trimmed.startswith("if ") or trimmed.startswith("elif "):
                    anchors.append(_SourceAnchor(String("if"), cur_fn, lno))
                else:
                    var lhs_id = _extract_leading_ident(trimmed)
                    if lhs_id.byte_length() > 0:
                        anchors.append(_SourceAnchor(String("assign"), cur_fn + ":" + lhs_id, lno))

    # Map every meaningful WGSL line back to its originating Mojo line
    var w_lines = _split_lines_raw(wgsl_src)
    var w_struct = String("")
    var w_fn = String("")
    var w_fn_mojo_line = 1
    var brace_depth = 0
    var last_mojo_line = 1

    for i in range(len(w_lines)):
        var wlno = i + 1
        var trimmed = _strip_ws(w_lines[i])
        if trimmed.byte_length() == 0:
            continue

        # Update brace depth tracking
        var open_br = 0
        var close_br = 0
        var tb = trimmed.as_bytes()
        for ci in range(len(tb)):
            if tb[ci] == UInt8(123):
                open_br += 1
            elif tb[ci] == UInt8(125):
                close_br += 1

        if trimmed.startswith("struct "):
            var sname = _extract_ident_after(trimmed, String("struct "))
            w_struct = sname
            w_fn = String("")
            var ml = _find_anchor_line(anchors, String("struct"), sname)
            if ml > 0:
                last_mojo_line = ml
                entries.append(SourceMapEntry(wlno, ml, String("struct")))
        elif trimmed.startswith("fn "):
            var fname = _extract_ident_after(trimmed, String("fn "))
            w_fn = fname
            w_struct = String("")
            var ml = _find_func_anchor_line(anchors, fname)
            if ml > 0:
                w_fn_mojo_line = ml
                last_mojo_line = ml
                entries.append(SourceMapEntry(wlno, ml, String("func")))
        elif trimmed.startswith("@group(") or trimmed.startswith("var<workgroup>"):
            # Extract binding var name after `var<...> ` or `var `
            var vname = String("")
            var toks = tokenize_mojo_shader(trimmed)
            for ti in range(len(toks)):
                if toks[ti].text == "var":
                    var k = ti + 1
                    if k < len(toks) and toks[k].text == "<":
                        while k < len(toks) and toks[k].text != ">":
                            k += 1
                        k += 1
                    if k < len(toks) and toks[k].kind == TOK_IDENT:
                        vname = toks[k].text
                    break
            var ml = _find_anchor_line(anchors, String("bind"), vname)
            if ml > 0:
                last_mojo_line = ml
                entries.append(SourceMapEntry(wlno, ml, String("binding")))
        elif trimmed.startswith("const "):
            var cname = _extract_ident_after(trimmed, String("const "))
            var ml = _find_anchor_line(anchors, String("const"), cname)
            if ml > 0:
                last_mojo_line = ml
                entries.append(SourceMapEntry(wlno, ml, String("const")))
        elif w_struct.byte_length() > 0 and brace_depth > 0 and not trimmed.startswith("}"):
            # Struct field line (may start with `@builtin(...)` / `@location(...)` / `@align(...)`)
            var scan = trimmed
            var sb = scan.as_bytes()
            var k = 0
            while k < len(sb):
                if sb[k] == UInt8(64):  # '@'
                    while k < len(sb) and sb[k] != UInt8(41) and sb[k] != UInt8(32):
                        k += 1
                    if k < len(sb) and sb[k] == UInt8(41):
                        k += 1
                    while k < len(sb) and sb[k] == UInt8(32):
                        k += 1
                else:
                    break
            var fname = _extract_leading_ident(_slice_str(scan, k, len(sb)))
            var ml = _find_anchor_line(anchors, String("field"), w_struct + "." + fname)
            if ml > 0:
                last_mojo_line = ml
                entries.append(SourceMapEntry(wlno, ml, String("field")))
        elif w_fn.byte_length() > 0 and brace_depth > 0:
            var ml = -1
            var tag = String("body")
            if trimmed.startswith("let ") or trimmed.startswith("var "):
                var kw = String("let ") if trimmed.startswith("let ") else String("var ")
                var vname = _extract_ident_after(trimmed, kw)
                ml = _find_anchor_line(anchors, String("stmt"), w_fn + ":" + vname)
                tag = String("stmt")
            elif trimmed.startswith("return"):
                ml = _find_anchor_line(anchors, String("return"), w_fn)
                tag = String("return")
            elif trimmed.startswith("for ") or trimmed.startswith("for("):
                ml = _find_anchor_line(anchors, String("for"), w_fn)
                tag = String("ctrl")
            elif trimmed.startswith("while ") or trimmed.startswith("while("):
                ml = _find_anchor_line(anchors, String("while"), w_fn)
                tag = String("ctrl")
            elif trimmed.startswith("if ") or trimmed.startswith("if(") or trimmed.startswith("} else"):
                ml = _find_anchor_line(anchors, String("if"), w_fn)
                tag = String("ctrl")
            elif not trimmed.startswith("}"):
                var lhs_id = _extract_leading_ident(trimmed)
                if lhs_id.byte_length() > 0:
                    ml = _find_anchor_line(anchors, String("assign"), w_fn + ":" + lhs_id)
                    if ml < 0:
                        ml = _find_anchor_line(anchors, String("stmt"), w_fn + ":" + lhs_id)
                    tag = String("stmt")
            if ml < 0:
                ml = w_fn_mojo_line if w_fn_mojo_line > 0 else last_mojo_line
            else:
                last_mojo_line = ml
            entries.append(SourceMapEntry(wlno, ml, tag))

        brace_depth += open_br - close_br
        if brace_depth <= 0:
            brace_depth = 0
            if close_br > 0:
                w_struct = String("")
                w_fn = String("")

    return entries^


def map_wgsl_line_to_mojo(entries: List[SourceMapEntry], wgsl_line: Int) -> Int:
    """Resolve a 1-based WGSL line number to its originating 1-based Mojo line number.
    Returns exact match if present, else nearest preceding entry, or `-1` if unmapped."""
    if len(entries) == 0 or wgsl_line <= 0:
        return -1
    var best_wgsl = -1
    var best_mojo = -1
    for i in range(len(entries)):
        var e = entries[i].copy()
        if e.wgsl_line == wgsl_line:
            return e.mojo_line
        if e.wgsl_line < wgsl_line and e.wgsl_line > best_wgsl:
            best_wgsl = e.wgsl_line
            best_mojo = e.mojo_line
    if best_mojo > 0:
        return best_mojo
    return entries[0].mojo_line


def _escape_json_str(s: String) -> String:
    var b = s.as_bytes()
    var out = String("")
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(34):  # '"'
            out += '\\"'
        elif c == UInt8(92):  # '\\'
            out += "\\\\"
        elif c == UInt8(10):
            out += "\\n"
        elif c == UInt8(13):
            out += "\\r"
        elif c == UInt8(9):
            out += "\\t"
        else:
            out += chr(Int(c))
    return out


def format_source_map_json(entries: List[SourceMapEntry]) -> String:
    """Serialize `List[SourceMapEntry]` into a compact, valid JSON source map string."""
    var out = '{"version": 1, "count": ' + String(len(entries)) + ', "mappings": ['
    for i in range(len(entries)):
        if i > 0:
            out += ", "
        var e = entries[i].copy()
        out += (
            '{"wgsl_line": '
            + String(e.wgsl_line)
            + ', "mojo_line": '
            + String(e.mojo_line)
            + ', "pass_tag": "'
            + _escape_json_str(e.pass_tag)
            + '"}'
        )
    out += "]}"
    return out
