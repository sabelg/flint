// Public API of a loaded sketch. The iframe owns its canvas and input listeners.
// Supports both same-origin direct `window.flintViewer` (v1) and cross-origin
// `MessageChannel` RPC (v2) with origin allowlisting.
function attachFlintViewer({
  canvas,
  scene,
  pickAt,
  rayAt,
  projectPoint,
  architectureRay,
  addPlacementLight,
  setPlacementContacts,
  query,
  setView,
  setLookFrom,
  setExposure,
  loadModel,
  resources,
  setPaused,
  getPaused,
  getCameraState,
  getRenderSnapshot,
  getTweaks,
  setTweak,
  getRemixHash,
  applyRemixHash,
  loadGhost,
  clearGhost,
  getGhostState,
  joinRoom,
  leaveRoom,
  getRoomState,
  getBackend,
}) {
  const listeners = new Set();
  let down;
  function start(event) {
    if (event.target === canvas && event.isPrimary && event.button === 0)
      down = { id: event.pointerId, x: event.clientX, y: event.clientY };
    else down = null;
  }
  function finish(event) {
    const tap = down;
    down = null;
    if (!tap || event.pointerId !== tap.id || Math.hypot(event.clientX - tap.x, event.clientY - tap.y) > 5) return;
    const box = canvas.getBoundingClientRect();
    const hit = pickAt((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
    if (hit) for (const callback of listeners) callback(hit);
  }
  function cancel() {
    down = null;
  }

  function isOriginAllowed(origin) {
    const meta = document.querySelector('meta[name="flint-embed-origins"]');
    const raw = (meta?.content || document.documentElement?.dataset?.embedOrigins || "*").trim();
    if (!raw || raw === "*" || raw.startsWith("@FLINT_")) return true;
    const allowed = raw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    if (allowed.includes("*")) return true;
    return allowed.includes(origin);
  }

  const viewer = Object.freeze({
    version: 1,
    rpcVersion: 2,
    find: (name, index) => scene.find(name, index),
    setVisible(name, visible) {
      scene.group(name).visible = visible;
    },
    setOpacity(name, opacity) {
      scene.group(name).opacity = opacity;
    },
    setView,
    setLookFrom,
    setExposure,
    loadModel,
    resources,
    pickAt,
    rayAt,
    projectPoint,
    architectureRay,
    addPlacementLight,
    setPlacementContacts,
    raycastMeshBatch: query,
    pause() {
      if (typeof setPaused === "function") setPaused(true);
      return true;
    },
    resume() {
      if (typeof setPaused === "function") setPaused(false);
      return true;
    },
    isPaused() {
      return typeof getPaused === "function" ? Boolean(getPaused()) : false;
    },
    // Keep bulk geometry access local. Do not add it to the RPC allowlist.
    getRenderSnapshot(options) {
      return typeof getRenderSnapshot === "function" ? getRenderSnapshot(options) : null;
    },
    getCameraState() {
      return typeof getCameraState === "function" ? getCameraState() : null;
    },
    getTweaks() {
      if (typeof getTweaks === "function") return getTweaks();
      const api = window.flintTweaks;
      if (!api) return {};
      const out = {};
      for (const name of api.list()) out[name] = api.get(name);
      return out;
    },
    setTweak(name, value) {
      if (typeof setTweak === "function") return setTweak(name, value);
      return window.flintTweaks ? window.flintTweaks.set(name, value) : false;
    },
    getRemixHash() {
      return typeof getRemixHash === "function" ? getRemixHash() : location.hash || "";
    },
    applyRemixHash(hashStr) {
      return typeof applyRemixHash === "function" ? applyRemixHash(hashStr) : false;
    },
    loadGhost(payload) {
      return typeof loadGhost === "function" ? loadGhost(payload) : null;
    },
    clearGhost() {
      if (typeof clearGhost === "function") clearGhost();
      return true;
    },
    getGhostState() {
      return typeof getGhostState === "function" ? getGhostState() : null;
    },
    joinRoom(code, relayUrl) {
      if (typeof joinRoom === "function") return joinRoom(code, relayUrl);
      return window.flintRoomClient ? window.flintRoomClient.join(code, relayUrl) : null;
    },
    leaveRoom() {
      if (typeof leaveRoom === "function") {
        leaveRoom();
        return true;
      }
      if (window.flintRoomClient) {
        window.flintRoomClient.leave();
        return true;
      }
      return false;
    },
    getRoomState() {
      if (typeof getRoomState === "function") return getRoomState();
      return window.flintRoomClient ? window.flintRoomClient.getState() : null;
    },
    getBackend() {
      if (typeof getBackend === "function") return getBackend();
      const backend = canvas?.dataset?.renderBackend || (window.flintWebGPURenderer ? "webgpu" : "webgl2");
      return {
        backend,
        tier: backend === "webgpu" ? 1 : 0,
        stats: window.flintWebGPURenderer?.getStats?.() || null,
      };
    },
    onPick(callback) {
      if (typeof callback !== "function") throw TypeError("Expected a pick callback");
      if (!listeners.size) {
        document.addEventListener("pointerdown", start, true);
        document.addEventListener("pointerup", finish, true);
        document.addEventListener("pointercancel", cancel, true);
      }
      listeners.add(callback);
      return () => {
        listeners.delete(callback);
        if (!listeners.size) {
          document.removeEventListener("pointerdown", start, true);
          document.removeEventListener("pointerup", finish, true);
          document.removeEventListener("pointercancel", cancel, true);
          cancel();
        }
      };
    },
  });

  window.flintViewer = viewer;

  const RPC_METHODS = new Set([
    "find",
    "setVisible",
    "setOpacity",
    "setView",
    "setLookFrom",
    "setExposure",
    "loadModel",
    "resources",
    "pickAt",
    "raycastMeshBatch",
    "pause",
    "resume",
    "isPaused",
    "getCameraState",
    "getTweaks",
    "setTweak",
    "getRemixHash",
    "applyRemixHash",
    "loadGhost",
    "clearGhost",
    "getGhostState",
    "joinRoom",
    "leaveRoom",
    "getRoomState",
    "getBackend",
  ]);

  function bindRpcPort(port) {
    let unsubPick = null;
    const onTweak = (event) => {
      try {
        port.postMessage({ type: "flint-event", event: "tweak-change", detail: event.detail });
      } catch {}
    };
    const onGhostPose = (event) => {
      try {
        port.postMessage({ type: "flint-event", event: "ghost-pose", detail: event.detail });
      } catch {}
    };
    const onRoomState = (event) => {
      try {
        port.postMessage({ type: "flint-event", event: "room-state", detail: event.detail });
      } catch {}
    };
    const onRoomPeer = (event) => {
      try {
        port.postMessage({ type: "flint-event", event: "room-peer", detail: event.detail });
      } catch {}
    };
    window.addEventListener("flint-tweak-change", onTweak);
    window.addEventListener("flint-ghost-pose", onGhostPose);
    window.addEventListener("flint-room-state", onRoomState);
    window.addEventListener("flint-room-peer", onRoomPeer);

    port.onmessage = async (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "flint-disconnect") {
        if (unsubPick) {
          unsubPick();
          unsubPick = null;
        }
        window.removeEventListener("flint-tweak-change", onTweak);
        window.removeEventListener("flint-ghost-pose", onGhostPose);
        window.removeEventListener("flint-room-state", onRoomState);
        window.removeEventListener("flint-room-peer", onRoomPeer);
        port.close();
        return;
      }
      if (msg.type !== "flint-rpc") return;
      const { id, method, args = [] } = msg;
      try {
        if (method === "subscribePick") {
          if (!unsubPick) {
            unsubPick = viewer.onPick((hit) => {
              try {
                port.postMessage({ type: "flint-event", event: "pick", detail: hit });
              } catch {}
            });
          }
          port.postMessage({ type: "flint-rpc-result", id, ok: true, result: true });
          return;
        }
        if (method === "unsubscribePick") {
          if (unsubPick) {
            unsubPick();
            unsubPick = null;
          }
          port.postMessage({ type: "flint-rpc-result", id, ok: true, result: true });
          return;
        }
        if (!RPC_METHODS.has(method) || typeof viewer[method] !== "function") {
          throw Error("Unknown Flint viewer RPC method: " + method);
        }
        const rawResult = await viewer[method](...(Array.isArray(args) ? args : []));
        // Strip non-cloneable methods (e.g., loadModel handle) if needed over MessageChannel.
        let safeResult = rawResult;
        if (method === "loadModel" && rawResult && typeof rawResult === "object") {
          safeResult = { loaded: true };
        }
        port.postMessage({ type: "flint-rpc-result", id, ok: true, result: safeResult });
      } catch (err) {
        port.postMessage({
          type: "flint-rpc-result",
          id,
          ok: false,
          error: err?.message || String(err),
        });
      }
    };
    port.start?.();
    port.postMessage({ type: "flint-connected", version: 2, apiVersion: viewer.version });
  }

  if (!window.__flintBridgeInstalled) {
    window.__flintBridgeInstalled = true;
    window.addEventListener("message", (event) => {
      const msg = event.data;
      if (!msg || typeof msg !== "object") return;
      if (!isOriginAllowed(event.origin)) return;
      if (msg.type === "flint-ping") {
        try {
          event.source?.postMessage(
            { type: "flint-pong", version: 2, ready: Boolean(window.flintViewer) },
            event.origin === "null" ? "*" : event.origin,
          );
        } catch {}
        return;
      }
      if (msg.type === "flint-connect" && msg.version === 2 && event.ports?.[0]) {
        bindRpcPort(event.ports[0]);
      }
    });
  }

  window.dispatchEvent(new Event("flint-ready"));
  if (window.parent && window.parent !== window) {
    try {
      window.parent.postMessage({ type: "flint-ready", version: 2, apiVersion: viewer.version }, "*");
    } catch {}
  }
}
