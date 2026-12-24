"""Flint v6 Native CAD CLI Entrypoint (`tools/cad_v6_tool.mojo`).

Subcommands:
  info         Emit JSON capability summary with live v6 CAD module probes
  gcs-demo     Run 2D sketch + 3D FrameSE3 assembly mate GCS solve
  fillet-demo  Run Class-A G2 rolling-ball fillet + 3-corner spherical blend
  ap242-demo   Run ISO 10303-21 AP242 Trimmed NURBS + STYLED_ITEM + PMI round-trip
  gpu-bench    Run all 4 MAX 26.8 GPU CAD kernels with CPU<->GPU parity verification
"""

from std.sys import argv

from flint.procedural.cad_v6_cli import run_cad_v6_command


def main() raises:
    var args = argv()
    var cmd = String("info")
    if len(args) > 1:
        cmd = String(args[1])
    print(run_cad_v6_command(cmd))
