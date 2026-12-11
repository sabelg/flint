# Optional offline asset-processing tools. The Flint engine has no VTK dependency.
FROM ubuntu:24.04
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates cmake g++ gcc git libvtk9-dev ninja-build python3-nibabel \
    xauth xvfb && rm -rf /var/lib/apt/lists/*
ARG ACVD_REV=1a12f0f3dbc92927a746653dfa3f3baa78650394
COPY *.patch NOTICE /opt/acvd/
RUN git init /opt/acvd/source && cd /opt/acvd/source && \
    git fetch --depth=1 https://github.com/valette/ACVD.git "$ACVD_REV" && \
    git checkout --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "$ACVD_REV" && \
    git apply /opt/acvd/*.patch && \
    cmake -S . -B /opt/acvd/build -G Ninja -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /opt/acvd/build --parallel 6
ENV PATH="/opt/acvd/build/bin:${PATH}"
WORKDIR /work
