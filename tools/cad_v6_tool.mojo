"""Flint v6 Native CAD CLI Entrypoint (`tools/cad_v6_tool.mojo`).

Subcommands:
  info               Emit JSON capability summary across all 14 v6 CAD modules
  gcs-demo           Run 2D sketch + 3D FrameSE3 assembly mate GCS solve
  fillet-demo        Run Class-A G2 rolling-ball fillet + 3-corner spherical blend
  ap242-demo         Run ISO 10303-21 AP242 Trimmed NURBS + STYLED_ITEM + PMI round-trip
  gpu-bench          Run all 4 MAX 26.8 GPU CAD kernels with CPU<->GPU parity verification
  boolean-demo       Run unified curved B-Rep boolean (Box - Cylinder) + watertight CDT
  feature-tree-demo  Run 5-feature parametric FeatureTree build + rollback + edit + draft
  hlr-demo           Run analytical HLR projection + ISO Third-Angle SVG blueprint
  shapefix-demo      Run ShapeFix solid healing on a corrupted B-Rep box
  step-import [FILE] Run commercial STEP AP242 importer on FILE or built-in CAx-IF sample
"""

from std.collections import List
from std.ffi import external_call
from std.sys import argv

from flint.procedural.cad_v6_cli import run_cad_v6_cli


def main() raises:
    var raw_args = argv()
    var args = List[String](capacity=len(raw_args))
    for i in range(len(raw_args)):
        args.append(String(raw_args[i]))
    var rc = run_cad_v6_cli(args)
    if rc != 0:
        external_call["exit", NoneType](Int32(rc))
