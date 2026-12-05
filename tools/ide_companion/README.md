# Flint Engine v5 IDE Companion (VS Code / Cursor / Zed)

Dock Flint's hot-reloading native Vulkan 1.3 viewport right next to your `.mojo` source files with automatic Mojo LSP + MCP v2 configuration and click-to-source navigation.

## Components
- **`package.json` & `extension.js`**: Zero-dependency VS Code & Cursor extension that:
  - Launches `tools/sketch_live.py --ide-bridge --embed-token <nonce>` bound strictly to `127.0.0.1`.
  - Docks the live Vulkan framebuffer stream inside a WebviewPanel (`Flint: Open Docked Live Vulkan Viewport`).
  - Polls the authenticated `/api/ide/open` bridge endpoint to jump to `(path, line, col)` emitted by Studio's `ide.open` MCP tool.
  - Auto-configures `.vscode/settings.json` (Mojo LSP include paths `-I src -I tests`) and `.mcp.json` (`tools/flint.sh studio --mcp-stdio`).
- **`extension.toml`**: Zed companion manifest registering Mojo LSP, Flint Studio MCP v2 context server, and the authenticated live Vulkan bridge task.

## Security Model
- Loopback-only (`127.0.0.1`) HTTP server with strict `Host` validation.
- All dev-bridge endpoints (`/api/health`, `/api/ide/open`, `/api/tweaks`) and iframe embedding require a per-session cryptographically random `X-Flint-Token` / `?token=` verified via constant-time `hmac.compare_digest`.
- Every `ide.open` path is strictly confined inside `--workspace-root` (symlink & `..` traversal rejected).

## Quick Verification
```bash
node --check tools/ide_companion/extension.js
python3 -m py_compile tools/sketch_live.py
```
