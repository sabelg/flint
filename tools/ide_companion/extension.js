"use strict";

const childProcess = require("child_process");
const crypto = require("crypto");
const fs = require("fs");
const http = require("http");
const os = require("os");
const path = require("path");

/**
 * Locate the Mojo compiler binary (env -> workspace `.pixi` -> `mojo` on PATH).
 */
function resolveMojoExecutable(workspaceRoot) {
  if (process.env.FLINT_MOJO_BIN && fs.existsSync(process.env.FLINT_MOJO_BIN)) {
    return process.env.FLINT_MOJO_BIN;
  }
  const pixiMojo = path.join(workspaceRoot, ".pixi", "envs", "default", "bin", "mojo");
  if (fs.existsSync(pixiMojo)) {
    return pixiMojo;
  }
  return "mojo";
}

/**
 * Build the argument vector for compiling a `.mojo` sketch into a `.so` shared library
 * suitable for `flint-sketch-host` (`--emit shared-lib`).
 */
function buildMojoCompileCommand(workspaceRoot, mojoPath, outSoPath, opts = {}) {
  const compiler = opts.mojoBin || resolveMojoExecutable(workspaceRoot);
  const opt = opts.optLevel || "-O1";
  const srcDir = path.join(workspaceRoot, "src");
  const guestDir = path.dirname(path.resolve(mojoPath));
  const args = [
    "build",
    path.resolve(mojoPath),
    "--emit",
    "shared-lib",
    "-o",
    path.resolve(outSoPath),
    "-I",
    srcDir,
    "-I",
    guestDir,
    opt,
  ];
  return { compiler, args };
}

/**
 * Synchronously compile `.mojo` -> `.so` (atomic rename) before invoking `flint-sketch-host`.
 */
function compileMojoToSo(workspaceRoot, mojoPath, outSoPath, opts = {}) {
  const resolvedMojo = path.resolve(mojoPath);
  const resolvedSo = path.resolve(outSoPath);
  fs.mkdirSync(path.dirname(resolvedSo), { recursive: true });
  const stagingSo = resolvedSo.replace(/\.so$/, "") + ".next.so";
  const { compiler, args } = buildMojoCompileCommand(workspaceRoot, resolvedMojo, stagingSo, opts);
  const run = childProcess.spawnSync(compiler, args, {
    cwd: workspaceRoot,
    encoding: "utf8",
  });
  if (run.error) {
    throw run.error;
  }
  if (run.status !== 0) {
    const detail = (run.stderr || run.stdout || "").trim();
    throw new Error(`mojo build failed (${run.status}): ${detail}`);
  }
  fs.chmodSync(stagingSo, 0o755);
  fs.renameSync(stagingSo, resolvedSo);
  return resolvedSo;
}

/**
 * Resolve optional VS Code API cleanly so pure helper functions remain testable under plain Node.
 */
function loadVscode() {
  try {
    // eslint-disable-next-line import/no-unresolved
    return require("vscode");
  } catch (_) {
    return null;
  }
}

/**
 * Build workspace `.vscode/settings.json` Mojo LSP include config & `.mcp.json` Flint MCP v2 entry.
 */
function buildWorkspaceConfigs(workspaceRoot) {
  const mcpConfig = {
    mcpServers: {
      "flint-studio": {
        command: "bash",
        args: [path.join("tools", "flint.sh"), "studio", "--mcp-stdio"],
        cwd: workspaceRoot,
        env: {
          FLINT_WORKSPACE_ROOT: workspaceRoot,
        },
      },
    },
  };

  const lspSettings = {
    "mojo.lsp.includeDirs": ["src", "tests", ".flint/packages"],
    "mojo.modularHomePath": "${workspaceFolder}/.pixi/envs/default",
    "flint.mcpEndpoint": "stdio://tools/flint.sh studio --mcp-stdio",
  };

  return { mcpConfig, lspSettings };
}

/**
 * Write or merge `.mcp.json` and `.vscode/settings.json` without clobbering user settings.
 */
function ensureWorkspaceConfigs(workspaceRoot) {
  const { mcpConfig, lspSettings } = buildWorkspaceConfigs(workspaceRoot);
  const mcpPath = path.join(workspaceRoot, ".mcp.json");
  let existingMcp = {};
  if (fs.existsSync(mcpPath)) {
    try {
      existingMcp = JSON.parse(fs.readFileSync(mcpPath, "utf8"));
    } catch (_) {
      existingMcp = {};
    }
  }
  existingMcp.mcpServers = Object.assign({}, existingMcp.mcpServers || {}, mcpConfig.mcpServers);
  fs.writeFileSync(mcpPath, JSON.stringify(existingMcp, null, 2) + "\n", "utf8");

  const vscodeDir = path.join(workspaceRoot, ".vscode");
  fs.mkdirSync(vscodeDir, { recursive: true });
  const settingsPath = path.join(vscodeDir, "settings.json");
  let existingSettings = {};
  if (fs.existsSync(settingsPath)) {
    try {
      existingSettings = JSON.parse(fs.readFileSync(settingsPath, "utf8"));
    } catch (_) {
      existingSettings = {};
    }
  }
  const mergedSettings = Object.assign({}, lspSettings, existingSettings);
  fs.writeFileSync(settingsPath, JSON.stringify(mergedSettings, null, 2) + "\n", "utf8");
  return { mcpPath, settingsPath };
}

/**
 * Build the docked Webview HTML embedding the authenticated loopback Vulkan stream.
 */
function buildLiveViewportHtml(bridgeUrl, token, guestFile) {
  const safeSrc = `${bridgeUrl}?token=${encodeURIComponent(token)}`;
  const nonce = crypto.randomBytes(16).toString("hex");
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta http-equiv="Content-Security-Policy"
        content="default-src 'none'; frame-src ${bridgeUrl} http://127.0.0.1:*; style-src 'unsafe-inline'; script-src 'nonce-${nonce}'; connect-src ${bridgeUrl} http://127.0.0.1:*;" />
  <title>Flint Live Vulkan Viewport</title>
  <style>
    html, body { margin: 0; padding: 0; height: 100%; background: #0c0e14; color: #e2e8f0; font-family: system-ui, sans-serif; display: flex; flex-direction: column; }
    header { display: flex; align-items: center; justify-content: space-between; padding: 6px 10px; background: #141824; border-bottom: 1px solid #262d3d; font-size: 12px; }
    .badge { padding: 2px 8px; border-radius: 999px; background: rgba(52, 211, 153, 0.16); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.4); }
    .controls { display: flex; gap: 6px; }
    button { background: #1f2937; color: #f8fafc; border: 1px solid #374151; border-radius: 5px; padding: 3px 8px; font-size: 11px; cursor: pointer; }
    button:hover { background: #374151; }
    iframe { flex: 1; width: 100%; border: 0; background: #090b10; }
  </style>
</head>
<body>
  <header>
    <div><strong>Flint Live Vulkan</strong> &middot; <code>${guestFile}</code></div>
    <div class="controls">
      <span class="badge">Hot-Reload Loopback</span>
      <button id="reloadBtn" type="button">Reload Frame</button>
    </div>
  </header>
  <iframe id="viewportFrame" src="${safeSrc}" allow="pointer-lock"></iframe>
  <script nonce="${nonce}">
    const frame = document.getElementById("viewportFrame");
    document.getElementById("reloadBtn").addEventListener("click", () => {
      frame.src = frame.src;
    });
  </script>
</body>
</html>`;
}

/**
 * Authenticated GET request against the loopback `tools/sketch_live.py` dev-bridge.
 */
function bridgeGetJson(authority, route, token) {
  return new Promise((resolve, reject) => {
    const [host, portStr] = authority.split(":");
    const req = http.request(
      {
        hostname: host || "127.0.0.1",
        port: Number(portStr),
        path: route,
        method: "GET",
        headers: {
          Host: authority,
          "X-Flint-Token": token,
        },
        timeout: 2000,
      },
      (res) => {
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          body += chunk;
        });
        res.on("end", () => {
          if (res.statusCode !== 200) {
            reject(new Error(`Bridge HTTP ${res.statusCode}`));
            return;
          }
          try {
            resolve(JSON.parse(body));
          } catch (err) {
            reject(err);
          }
        });
      }
    );
    req.on("error", reject);
    req.on("timeout", () => {
      req.destroy(new Error("Bridge request timeout"));
    });
    req.end();
  });
}

/**
 * Authenticated POST JSON request against the loopback `tools/sketch_live.py` dev-bridge.
 */
function bridgePostJson(authority, route, token, payload) {
  return new Promise((resolve, reject) => {
    const [host, portStr] = authority.split(":");
    const bodyStr = JSON.stringify(payload || {});
    const req = http.request(
      {
        hostname: host || "127.0.0.1",
        port: Number(portStr),
        path: route,
        method: "POST",
        headers: {
          Host: authority,
          "X-Flint-Token": token,
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(bodyStr, "utf8"),
        },
        timeout: 2000,
      },
      (res) => {
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          body += chunk;
        });
        res.on("end", () => {
          if (res.statusCode !== 200) {
            reject(new Error(`Bridge HTTP ${res.statusCode}`));
            return;
          }
          try {
            resolve(JSON.parse(body));
          } catch (err) {
            reject(err);
          }
        });
      }
    );
    req.on("error", reject);
    req.on("timeout", () => {
      req.destroy(new Error("Bridge request timeout"));
    });
    req.write(bodyStr);
    req.end();
  });
}

function activate(context) {
  const vscode = loadVscode();
  if (!vscode) {
    return;
  }

  let bridgeProc = null;
  let pollTimer = null;
  let lastOpenSeq = 0;
  let activeAuthority = "";
  let activeToken = "";
  let panel = null;

  function stopBridge() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
    if (bridgeProc) {
      bridgeProc.kill();
      bridgeProc = null;
    }
    activeAuthority = "";
    activeToken = "";
  }

  async function revealLocation(filePath, line, col) {
    const uri = vscode.Uri.file(filePath);
    const doc = await vscode.workspace.openTextDocument(uri);
    const editor = await vscode.window.showTextDocument(doc, vscode.ViewColumn.One);
    const pos = new vscode.Position(Math.max(0, (line || 1) - 1), Math.max(0, (col || 1) - 1));
    editor.selection = new vscode.Selection(pos, pos);
    editor.revealRange(new vscode.Range(pos, pos), vscode.TextEditorRevealType.InCenter);
  }

  function startBridgePoller() {
    if (pollTimer) {
      clearInterval(pollTimer);
    }
    pollTimer = setInterval(async () => {
      if (!activeAuthority || !activeToken) {
        return;
      }
      try {
        const resp = await bridgeGetJson(
          activeAuthority,
          `/api/ide/open?since=${lastOpenSeq}`,
          activeToken
        );
        if (resp && resp.ok && Array.isArray(resp.events)) {
          for (const ev of resp.events) {
            lastOpenSeq = Math.max(lastOpenSeq, ev.seq || 0);
            await revealLocation(ev.path, ev.line, ev.col);
          }
        }
      } catch (_) {
        // Ignore transient poll errors during hot-reload restart.
      }
    }, 350);
  }

  const workspaceRoot =
    (vscode.workspace.workspaceFolders &&
      vscode.workspace.workspaceFolders[0] &&
      vscode.workspace.workspaceFolders[0].uri.fsPath) ||
    process.cwd();

  const cfg = vscode.workspace.getConfiguration("flint");
  if (cfg.get("autoConfigureMcp", true)) {
    try {
      ensureWorkspaceConfigs(workspaceRoot);
    } catch (_) {
      // Non-fatal if workspace is read-only.
    }
  }

  context.subscriptions.push(
    vscode.commands.registerCommand("flint.configureWorkspace", () => {
      const res = ensureWorkspaceConfigs(workspaceRoot);
      vscode.window.showInformationMessage(
        `Flint configured Mojo LSP (${path.basename(res.settingsPath)}) & MCP v2 (${path.basename(res.mcpPath)})`
      );
    }),
    vscode.commands.registerCommand("flint.stopLiveViewport", () => {
      stopBridge();
      if (panel) {
        panel.dispose();
        panel = null;
      }
    }),
    vscode.commands.registerCommand("flint.openLocation", async (arg) => {
      if (arg && arg.path) {
        await revealLocation(arg.path, arg.line || 1, arg.col || 1);
      }
    }),
    vscode.commands.registerCommand("flint.setTweak", async (arg) => {
      if (!activeAuthority || !activeToken) {
        vscode.window.showWarningMessage("Flint Live Vulkan bridge is not running.");
        return;
      }
      const name =
        (arg && arg.name) ||
        (await vscode.window.showInputBox({ prompt: "Tweak name (e.g. exposure)" }));
      if (!name) {
        return;
      }
      const rawVal =
        arg && arg.value !== undefined
          ? arg.value
          : await vscode.window.showInputBox({ prompt: `Value for ${name}` });
      if (rawVal === undefined) {
        return;
      }
      const parsedVal = Number.isNaN(Number(rawVal)) ? rawVal : Number(rawVal);
      await bridgePostJson(activeAuthority, "/api/tweaks", activeToken, {
        name,
        value: parsedVal,
      });
    }),
    vscode.commands.registerCommand("flint.openLiveViewport", () => {
      stopBridge();
      const activeEditor = vscode.window.activeTextEditor;
      const guestFile =
        (activeEditor && activeEditor.document && activeEditor.document.fileName) ||
        path.join(workspaceRoot, "examples", "sketches", "learn", "first_cube.mojo");

      const py = cfg.get("pythonPath", "python3");
      const hostBin = path.resolve(workspaceRoot, cfg.get("hostBinary", "build/flint-sketch-host"));
      const port = Number(cfg.get("bridgePort", 0));
      const token = crypto.randomBytes(24).toString("base64url");
      const script = path.join(workspaceRoot, "tools", "sketch_live.py");

      let launchGuest = guestFile;
      const extraArgs = [];
      if (guestFile.endsWith(".mojo")) {
        // Compile `.mojo` -> `.so` BEFORE invoking `flint-sketch-host` (which dlopens `.so` only).
        const outDir = path.join(os.tmpdir(), "flint-ide-companion");
        const targetSo = path.join(outDir, `${path.basename(guestFile, ".mojo")}.so`);
        try {
          launchGuest = compileMojoToSo(workspaceRoot, guestFile, targetSo);
          extraArgs.push("--source-watch", guestFile);
        } catch (err) {
          // Fall back to `sketch_live.py --compile-mojo` (which stages wrapper modules via sketch_sources.py).
          extraArgs.push("--compile-mojo");
        }
      }

      activeToken = token;
      bridgeProc = childProcess.spawn(
        py,
        [
          script,
          hostBin,
          launchGuest,
          "--port",
          String(port),
          "--ide-bridge",
          "--embed-token",
          token,
          "--workspace-root",
          workspaceRoot,
          ...extraArgs,
        ],
        { cwd: workspaceRoot }
      );

      bridgeProc.stdout.setEncoding("utf8");
      bridgeProc.stdout.on("data", (chunk) => {
        const m = /\[Flint IDE Bridge\]\s+url=(http:\/\/(127\.0\.0\.1:\d+)\/)/.exec(chunk);
        if (m) {
          const bridgeUrl = m[1];
          activeAuthority = m[2];
          panel = vscode.window.createWebviewPanel(
            "flintLiveVulkan",
            "Flint Live Vulkan",
            vscode.ViewColumn.Beside,
            { enableScripts: true, retainContextWhenHidden: true }
          );
          panel.webview.html = buildLiveViewportHtml(bridgeUrl, token, path.basename(guestFile));
          panel.onDidDispose(() => {
            panel = null;
            stopBridge();
          });
          startBridgePoller();
        }
      });
    }),
    { dispose: stopBridge }
  );
}

function deactivate() {}

module.exports = {
  activate,
  deactivate,
  resolveMojoExecutable,
  buildMojoCompileCommand,
  compileMojoToSo,
  buildWorkspaceConfigs,
  ensureWorkspaceConfigs,
  buildLiveViewportHtml,
  bridgeGetJson,
  bridgePostJson,
};
