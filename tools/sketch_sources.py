"""Find a sketch's local Mojo imports, and stage their guest-compatible sources."""
import hashlib
import re
import sys
import tokenize
from io import BytesIO
from pathlib import Path


FROM_SKETCH = re.compile(r"^(\s*from\s+)flint\.sketch(?:\.(?:stage|scatter))?(\s+import\b)", re.M)


def guest_source(source):
    """Map the public sketch module to its ABI-compatible guest implementation."""
    source = FROM_SKETCH.sub(r"\1flint.sketch.guest\2", source)
    source = re.sub(
        r"^(\s*import\s+)flint\.sketch(?:\.(?:stage|scatter))?(\s+as\s+\w+)",
        r"\1flint.sketch.guest\2", source, flags=re.M,
    )
    return re.sub(
        r"^(\s*)from\s+flint\s+import\s+sketch(?:\s+as\s+(\w+))?(?=[ \t]*(?:#|$))",
        lambda m: m[1] + "import flint.sketch.guest as " + (m[2] or "sketch"), source, flags=re.M,
    )


def local_sources(entry):
    root = entry.parent
    todo = [entry]
    found = {}
    while todo:
        path = todo.pop()
        if path in found:
            continue
        source = path.read_bytes()
        found[path] = source

        # Read imports as tokens, including package-relative and parenthesized imports.
        words = []
        try:
            for token in tokenize.tokenize(BytesIO(source).readline):
                if token.type == tokenize.NEWLINE:
                    for module in imported_modules(words):
                        depth = len(module) - len(module.lstrip("."))
                        base = path.parent if depth else root
                        for _ in range(max(0, depth - 1)):
                            base = base.parent
                        name = module[depth:]
                        target = base.joinpath(*name.split(".")) if name else base
                        if not target.is_relative_to(root):
                            continue
                        candidates = [target.with_suffix(".mojo"), target / "__init__.mojo"]
                        for parent in target.parents:
                            if parent == root or not parent.is_relative_to(root):
                                break
                            candidates.append(parent / "__init__.mojo")
                        todo.extend(p for p in candidates if p.is_relative_to(root) and p.is_file())
                    words.clear()
                elif token.type in (tokenize.NAME, tokenize.OP):
                    words.append(token.string)
        except (tokenize.TokenError, IndentationError, SyntaxError):
            # The compiler supplies the diagnostic; retain dependencies already found.
            pass
    return found


def imported_modules(words):
    if not words or words[0] not in ("from", "import"):
        return
    if words[0] == "from":
        if "import" not in words[1:]:
            return
        stop = words.index("import", 1)
        base = "".join(words[1:stop])
        if base:
            yield base
        names = words[stop + 1:]
    else:
        base = ""
        names = words[1:]
    group = []
    for word in [*names, ","]:
        if word == ",":
            if "as" in group:
                group = group[:group.index("as")]
            name = "".join(group)
            if name and all(part.isidentifier() for part in name.split(".")):
                yield base + ("" if not base or base.endswith(".") else ".") + name
            group = []
        elif word not in ("(", ")"):
            group.append(word)


def run():
    mode, entry, *args = sys.argv[1:]
    entry = Path(entry).absolute()
    try:
        sources = local_sources(entry)
    except OSError:
        if mode == "signature":
            print("missing")
            return
        raise
    if mode == "signature":
        digest = hashlib.sha256()
        for path, blob in sorted(sources.items()):
            digest.update(str(path.relative_to(entry.parent)).encode() + b"\0")
            digest.update(hashlib.sha256(blob).digest())
        print(f"{len(sources[entry])}:{digest.hexdigest()}")
    elif mode == "stage":
        dst = Path(args[0])
        dst.mkdir(parents=True, exist_ok=True)
        for old in dst.rglob("*.mojo"):
            old.unlink()
        for path, blob in sources.items():
            if path == entry:
                continue
            staged = dst / path.relative_to(entry.parent)
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text(guest_source(blob.decode()))
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    run()
