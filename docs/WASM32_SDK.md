# Direct wasm32 SDK

Flint's SDK produces freestanding wasm32 objects for sketch callbacks. Each native package contains the patched Mojo compiler, its matching standard library, LLD, shared libraries, the upstream patch, license notices and an SDK manifest. The filename identifies the upstream revision, patch digest and host.

## Install from a CI build

Download the artifact for your host from the **Direct wasm32 SDK** workflow. Unzip the Actions artifact to a directory such as `packages`, keeping the `.tar.gz` and its `.sha256` sidecar together. From the matching Flint checkout, run the installer with Python 3.12 or newer and a fresh destination directory.

```sh
python3 tools/wasm32_sdk.py install packages/flint-wasm32-*.tar.gz --prefix "$HOME/.local/flint-wasm32"
export FLINT_WASM32_MOJO="$HOME/.local/flint-wasm32/bin/mojo"
```

The installer checks the archive digest, host architecture and compiler pin, then compiles and links a wasm32 probe. You can move the installed directory and update `FLINT_WASM32_MOJO` to its new location.

## Build a callback

```sh
python3 tools/sketch_wasm.py --direct-wasm32 "$FLINT_WASM32_MOJO" \
  examples/sketches/learn/plate_gate/behavior.mojo build/plate-gate.wasm
```

On a machine with Flint's native sketch host and locked Pixi environment, build the complete interactive page with the CLI.

```sh
python3 tools/flint_cli.py publish web \
  --project examples/sketches/learn/plate_gate --out build/plate-gate-web
```

Web and PWA sketch callbacks prefer the direct SDK. Flint looks at `FLINT_WASM32_MOJO` first, then the source SDK in `build/wasm32-sdk` and the installed SDK in `~/.local/flint-wasm32`. An explicit path overrides discovery. If the SDK is unavailable or compilation fails, the default retries with the pinned compiler. Pass `--pinned-wasm32` to force the fallback or `--direct-wasm32` to make a direct failure fatal. Both flags work with `flint sketch` and `flint publish web`.

## Build and verify a package

```sh
python3 tools/wasm32_sdk.py package
```

Run this command natively on the target host. It downloads and verifies the pinned Modular source, applies Flint's patch, builds with the upstream Bazel wrapper and writes the archive and checksum to `build/wasm32-packages/`. Linux builds use `readelf`. macOS builds use Xcode command-line tools for `otool`, `install_name_tool` and ad-hoc code signing.

CI captures Plate and Gate's initial scene once with Flint's Linux sketch host. A fresh runner for each architecture downloads the corresponding SDK artifact and installs it before installing the pinned reference toolchain. Each runner compiles the sketch's Mojo callback and storage probe twice, links the modules and assembles both interactive pages from the shared scene. Chrome and Firefox replay a trusted Space press and a pointer click. For each input the test compares eight WebGL2 frame hashes against the same browser's pinned result. It also checks state persistence, initial values and isolation between Wasm instances. Each passing job uploads the browser versions, callback and scene digests, frame hashes and state values in `parity.json`.

To repeat a clean install against an existing artifact, open **Direct wasm32 SDK → Run workflow**, select the producer's branch and supply its run ID. Select a host to retest its package independently. CI checks that the producer used the same SDK inputs before downloading its package. The scene and callbacks are rebuilt from the current checkout. Leave the run ID empty to rebuild all three SDKs.
