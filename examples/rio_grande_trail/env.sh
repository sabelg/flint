# Shared settings, read by the other scripts. Set these first if yours differ:
#   E = the environment that holds mojo and MAX, PY = a Python with numpy, scipy, opencv and rasterio,
#   FLINT_OIDN_DIR = Open Image Denoise, FF = an ffmpeg with libsvtav1 and libx264
T=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(cd "$T/../.." && pwd)
E=${E:-$REPO/.pixi/envs/default}; PY=${PY:-python3}; FF=${FF:-ffmpeg}
mkdir -p "$T"/{bin,out,look/bike,bar}; cd "$T"
