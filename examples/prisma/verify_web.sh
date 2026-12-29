#!/usr/bin/env bash
# Rebuild the interactive examples into a fresh directory, then compare
# downloaded WebGPU frames with reference images produced by the native tool.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build/prisma
out="$(mktemp -d build/prisma/browser.XXXXXXXX)"
echo "Saving browser fixtures to $out" >&2
bash tools/flint.sh prisma web examples/prisma/takes/macro.json \
    --photo examples/prisma/takes/macro-photo.json --width 384 --spp 32 \
    --reference max --batch 2 --out "$out/coffee.html" >&2
build/flint-prisma gallery --width 384 --spp 16 --reference cpu --out "$out/gallery.html" >&2
build/flint-prisma web examples/prisma/espresso.json --photo examples/prisma/studio.json \
    --tour examples/prisma/espresso-tour.json --width 384 --spp 24 --batch 2 \
    --reference max --out "$out/espresso-tour.html" >&2
files=("$out/coffee.html" "$out/gallery.html" "$out/espresso-tour.html")
for name in dial espresso knot perfume alloy lens raspberry strawberry ruby nectar mira coins \
            morning macro amber marine alloy-rig grid mask fibers; do
    model="$name"
    args=()
    ref=max
    case "$name" in
        dial) config=; ref=cpu ;;
        espresso) config=studio ;;
        morning|macro) config="takes/$name-photo"; model="takes/$name" ;;
        knot|amber|marine) config="$name-photo" ;;
        alloy-rig) config=alloy-photo; model=alloy ;;
        grid) config=grid-photo; model=lens ;;
        raspberry|strawberry|nectar|ruby) config=berry-photo ;;
        coins|lens) config=lens-photo ;;
        mira|mask|fibers)
            model=mira
            config="mira-$name"
            if [[ "$name" == mira ]]; then config=mira-photo; fi
            args=(--guide examples/prisma/mira.ppm)
            ;;
        *) config=atelier-photo ;;
    esac
    if [[ -n "$config" ]]; then args+=(--photo "examples/prisma/$config.json"); fi
    build/flint-prisma web "examples/prisma/$model.json" --width 192 --spp 8 \
        --reference "$ref" "${args[@]}" --out "$out/$name.html" >&2
    files+=("$out/$name.html")
done
node examples/prisma/verify_browser.mjs "${files[@]}" | tee "$out/browser.jsonl"

# Verify that the optional automation host captures the existing accumulation.
args=(preview examples/prisma/espresso.json --photo examples/prisma/control.json --width 192)
build/flint-prisma "${args[@]}" --webgpu --spp 8 --progressive "$out/checkpoints" --out "$out/browser.png" >&2
for n in 1 4; do
    build/flint-prisma "${args[@]}" --backend webgpu --spp "$n" --out "$out/$n.ppm" >&2
    cmp "$out/$n.ppm" "$out/checkpoints/00$n.ppm"
done
build/flint-prisma "${args[@]}" --backend max --spp 8 --out "$out/max.png" >&2
build/flint-prisma compare "$out/max.png" "$out/browser.png" > "$out/capture.json"
