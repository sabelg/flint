"""Compile review tools with the standalone engine's normal compiler settings."""

import fcntl
import subprocess

from flint_cli import (
    ROOT,
    _collect_transitive_flint_deps,
    _compile_mojo_incremental,
    _resolve_mojo_env,
)


def compiled_tool(tool):
    """Build once for a batch of invocations using the same Mojo environment."""
    entry = ROOT / "tools/asset_authoring" / (tool + ".mojo")
    binary = ROOT / "build" / ("flint-authoring-" + tool)
    mojo, env = _resolve_mojo_env(ROOT)
    env.update(FLINT_WERROR="1", FLINT_DETERMINISTIC_FP="1")
    binary.parent.mkdir(exist_ok=True)
    with binary.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        deps = _collect_transitive_flint_deps(entry, ROOT / "src")
        newest = max(p.stat().st_mtime for p in [entry, *deps])
        ok, _, message, _ = _compile_mojo_incremental(
            mojo, entry, binary, "-O3", env, newest, 0
        )
        if not ok:
            raise ValueError(message)

    def invoke(*args, capture=False):
        return subprocess.run(
            [binary, *map(str, args)],
            env=env,
            check=True,
            stdout=subprocess.PIPE if capture else None,
            text=True,
        )

    return invoke


def run(tool, *args, capture=False):
    return compiled_tool(tool)(*args, capture=capture)
