# Flint Neon Wake — Single-Container Public Hosting (Static WebGPU + 39 KB Mojo WASM + 12-Player WebSocket Server)
# Build from Flint repository root:
#   docker build -f examples/neon_wake/Dockerfile -t flint-neon-wake .
#   docker run -p 8765:8765 flint-neon-wake
FROM python:3.12-slim

WORKDIR /app
COPY tools/sketch_wasm_math.js tools/sketch_meshlets.js tools/sketch_megabuffer.js tools/sketch_visbuffer.js tools/sketch_webgpu.js ./tools/
COPY examples/neon_wake/index.html examples/neon_wake/neon_wake_hud.js examples/neon_wake/neon_wake.wasm examples/neon_wake/server.py ./examples/neon_wake/

ENV PORT=8765
EXPOSE 8765
CMD ["sh", "-c", "python3 examples/neon_wake/server.py --host 0.0.0.0 --port ${PORT:-8765}"]
