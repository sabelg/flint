"""Fixed ODX settings. Original media is always mounted read-only."""

PROFILES = {
    # feature quality, depth quality, DEM and ortho cm/px, mesh vertex budget
    "Preview": ("medium", "lowest", 15, 10, 120000),
    "Balanced": ("high", "medium", 5, 5, 300000),
    "Ultra": ("ultra", "ultra", 2, 1, 1000000),
}


def arguments(profile):
    if profile == "Legacy":
        return [
            "--skip-3dmodel",
            "--skip-report",
            "--dtm",
            "--dsm",
            "--pc-quality",
            "medium",
            "--mesh-size",
            "120000",
        ]
    features, depth, dem, ortho, vertices = PROFILES[profile]
    args = [
        "--skip-report",
        "--dtm",
        "--dsm",
        "--feature-quality",
        features,
        "--pc-quality",
        depth,
        "--dem-resolution",
        str(dem),
        "--orthophoto-resolution",
        str(ortho),
        "--mesh-size",
        str(vertices),
    ]
    args.append("--skip-3dmodel" if profile == "Preview" else "--gltf")
    if profile == "Ultra":
        # Keep original dimensions for undistortion. ODX separately scales
        # feature detection and depth maps according to image megapixels.
        args.append("--ignore-gsd")
    return args
