"""Score named image regions with Flint's native silhouette QA."""
from std.sys import argv
from flint.platform.os import read_bytes
from flint.render.qa_score import QaRoi, score_silhouette_masks

def main() raises:
    var a = argv()
    var width = Int(a[3])
    var height = Int(a[4])
    var regions = List[QaRoi]()
    for i in range(5, len(a), 5):
        regions.append(QaRoi(String(a[i]),
            Float32(Float64(a[i+1]))/Float32(width), Float32(Float64(a[i+2]))/Float32(height),
            Float32(Float64(a[i+3]))/Float32(width), Float32(Float64(a[i+4]))/Float32(height)))
    var result = score_silhouette_masks(read_bytes(String(a[1])),read_bytes(String(a[2])),width,height,regions)
    print(result.to_json(compact=False))
