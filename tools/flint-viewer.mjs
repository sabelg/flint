// Flint browser viewer API v1 + cross-origin MessageChannel RPC v2 + <flint-stage> Web Component.
// Zero external dependencies; preserves full synchronous `mountFlint` compatibility for same-origin embeds.

function createAbortError(message = "Viewer disposed") {
  if (typeof DOMException === "function") return new DOMException(message, "AbortError");
  const err = new Error(message);
  err.name = "AbortError";
  return err;
}

function parseAspectRatio(raw) {
  if (!raw || raw === "auto") return "";
  const cleaned = String(raw).trim();
  const ratioMatch = /^(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)$/.exec(cleaned);
  if (ratioMatch) {
    const w = Number(ratioMatch[1]);
    const h = Number(ratioMatch[2]);
    if (w > 0 && h > 0) return `${w} / ${h}`;
  }
  const num = Number(cleaned);
  if (Number.isFinite(num) && num > 0) return String(num);
  return "16 / 9";
}

function buildEmbedUrl(source, options = {}) {
  const base = typeof document !== "undefined" ? document.baseURI : "http://localhost/";
  const url = new URL(source, base);
  if (options.controls) url.searchParams.set("controls", String(options.controls));
  if (options.tweaks) url.searchParams.set("tweaks", String(options.tweaks));
  if (options.room) url.searchParams.set("room", String(options.room));
  if (options.relay) url.searchParams.set("relay", String(options.relay));
  if (options.backend) url.searchParams.set("flintBackend", String(options.backend));
  const hashParts = [];
  if (url.hash && url.hash.length > 1) hashParts.push(url.hash.slice(1));
  if (options.remix === true || options.remix === "true") {
    url.searchParams.set("remix", "1");
  } else if (options.remix && !hashParts.some((p) => p.startsWith("remix="))) {
    if (typeof options.remix === "string" && options.remix.length > 0) {
      hashParts.push("remix=" + encodeURIComponent(options.remix));
    }
  }
  if (options.ghost && !hashParts.some((p) => p.startsWith("ghost="))) {
    hashParts.push("ghost=" + encodeURIComponent(String(options.ghost)));
  }
  if (hashParts.length) url.hash = "#" + hashParts.join("&");
  return url;
}

export function mountFlint(
  container,
  source,
  {
    title = "Flint sketch",
    crossOrigin = "auto",
    allow = "fullscreen; xr-spatial-tracking",
    sandbox = null,
    timeoutMs = 30000,
    controls = null,
    tweaks = null,
    remix = null,
    ghost = null,
    room = null,
    relay = null,
    backend = null,
  } = {},
) {
  const url = buildEmbedUrl(source, { controls, tweaks, remix, ghost, room, relay, backend });
  const sameOrigin =
    crossOrigin !== true &&
    typeof location !== "undefined" &&
    url.origin !== "null" &&
    url.origin === location.origin;

  const frame = document.createElement("iframe");
  frame.title = title;
  frame.style.cssText = "display:block;border:0;width:100%;height:100%";
  if (allow) frame.setAttribute("allow", allow);
  if (sandbox) frame.setAttribute("sandbox", sandbox);

  let disposed = false;
  let readyApi = null;
  let rpcPort = null;
  let rpcNextId = 1;
  let rejectReady = null;
  let connectTimer = null;
  const pendingRpc = new Map();
  const cleanups = new Set();
  const eventListeners = {
    pick: new Set(),
    "tweak-change": new Set(),
    "ghost-pose": new Set(),
    "room-state": new Set(),
    "room-peer": new Set(),
  };

  function rpcCall(method, args = []) {
    if (disposed) return Promise.reject(createAbortError("Viewer disposed"));
    if (!rpcPort) return Promise.reject(Error("Await viewer.ready before use"));
    return new Promise((resolve, reject) => {
      const id = rpcNextId++;
      pendingRpc.set(id, { resolve, reject });
      try {
        rpcPort.postMessage({ type: "flint-rpc", id, method, args });
      } catch (err) {
        pendingRpc.delete(id);
        reject(err);
      }
    });
  }

  function establishCrossOriginChannel(resolve, reject) {
    const targetOrigin = url.origin === "null" ? "*" : url.origin;
    let connected = false;
    let handshakeInterval = null;
    let channel = null;

    function stopTimers() {
      if (handshakeInterval !== null) {
        clearInterval(handshakeInterval);
        handshakeInterval = null;
      }
      if (connectTimer !== null) {
        clearTimeout(connectTimer);
        connectTimer = null;
      }
    }

    function sendConnect() {
      if (disposed || connected || !frame.contentWindow) return;
      if (channel) {
        try {
          channel.port1.close();
        } catch {}
      }
      channel = new MessageChannel();
      channel.port1.onmessage = (event) => {
        const msg = event.data;
        if (!msg || typeof msg !== "object") return;
        if (msg.type === "flint-connected") {
          if (connected || disposed) return;
          connected = true;
          stopTimers();
          rpcPort = channel.port1;
          resolve();
          return;
        }
        if (msg.type === "flint-rpc-result") {
          const entry = pendingRpc.get(msg.id);
          if (!entry) return;
          pendingRpc.delete(msg.id);
          if (msg.ok) entry.resolve(msg.result);
          else entry.reject(Error(msg.error || "Flint viewer RPC error"));
          return;
        }
        if (msg.type === "flint-event") {
          const bucket = eventListeners[msg.event];
          if (bucket) {
            for (const cb of bucket) {
              try {
                cb(msg.detail);
              } catch {}
            }
          }
        }
      };
      channel.port1.start?.();
      try {
        frame.contentWindow.postMessage(
          { type: "flint-connect", version: 2 },
          targetOrigin,
          [channel.port2],
        );
      } catch (err) {
        stopTimers();
        reject(err);
      }
    }

    const onWindowMessage = (event) => {
      if (disposed || connected) return;
      if (event.source !== frame.contentWindow) return;
      if (targetOrigin !== "*" && event.origin !== targetOrigin) return;
      const msg = event.data;
      if (msg && typeof msg === "object" && (msg.type === "flint-ready" || msg.type === "flint-pong")) {
        sendConnect();
      }
    };
    window.addEventListener("message", onWindowMessage);
    cleanups.add(() => {
      stopTimers();
      window.removeEventListener("message", onWindowMessage);
    });

    frame.addEventListener(
      "load",
      () => {
        if (disposed || connected) return;
        sendConnect();
        handshakeInterval = setInterval(() => {
          if (disposed || connected) {
            stopTimers();
            return;
          }
          sendConnect();
        }, 250);
      },
      { once: true },
    );

    connectTimer = setTimeout(() => {
      if (!connected && !disposed) {
        stopTimers();
        reject(Error("Timed out connecting to cross-origin Flint viewer"));
      }
    }, timeoutMs);
  }

  const ready = new Promise((resolve, reject) => {
    rejectReady = reject;
    if (sameOrigin) {
      frame.addEventListener(
        "load",
        () => {
          if (disposed) return;
          try {
            const child = frame.contentWindow;
            const connect = () => {
              if (disposed) return;
              if (child.flintViewer?.version !== 1) {
                reject(Error("Unsupported Flint viewer version"));
                return;
              }
              readyApi = child.flintViewer;
              resolve();
            };
            if (child.flintViewer) return connect();
            const error = child.document.querySelector("#error");
            if (
              child.document.querySelector('meta[name="flint-viewer-api"]')?.content !== "1" ||
              error?.textContent.trim()
            ) {
              reject(Error(error?.textContent.trim() || "Re-export the sketch with Flint viewer API v1"));
              return;
            }
            child.addEventListener("flint-error", (event) => reject(Error(event.detail)), { once: true });
            child.addEventListener("flint-ready", connect, { once: true });
          } catch (error) {
            // Fallback to cross-origin MessageChannel if DOM access is blocked by sandbox/CSP.
            establishCrossOriginChannel(resolve, reject);
          }
        },
        { once: true },
      );
    } else {
      establishCrossOriginChannel(resolve, reject);
    }
  });

  // A mount may be disposed synchronously during a host component remount.
  ready.catch(() => {});

  function api() {
    if (!readyApi || disposed) throw Error(disposed ? "Viewer disposed" : "Await viewer.ready before use");
    return readyApi;
  }

  function dispatch(method, ...args) {
    if (disposed) throw Error("Viewer disposed");
    if (readyApi) return readyApi[method](...args);
    if (rpcPort) return rpcCall(method, args);
    throw Error("Await viewer.ready before use");
  }

  frame.src = url.href;
  container.append(frame);

  return {
    ready,
    frame,
    isCrossOrigin: !sameOrigin,
    resize(width, height) {
      if (disposed || ![width, height].every((n) => Number.isFinite(n) && n > 0))
        throw Error("Invalid viewer size or state");
      frame.style.width = width + "px";
      frame.style.height = height + "px";
    },
    call: (method, ...args) => dispatch(method, ...args),
    resources: () => dispatch("resources"),
    loadModel: (...args) => dispatch("loadModel", ...args),
    setView: (...args) => dispatch("setView", ...args),
    find: (...args) => dispatch("find", ...args),
    setVisible: (...args) => dispatch("setVisible", ...args),
    setOpacity: (...args) => dispatch("setOpacity", ...args),
    pickAt: (...args) => dispatch("pickAt", ...args),
    raycastMeshBatch: (...args) => dispatch("raycastMeshBatch", ...args),
    pause: () => dispatch("pause"),
    resume: () => dispatch("resume"),
    isPaused: () => dispatch("isPaused"),
    getCameraState: () => dispatch("getCameraState"),
    getTweaks: () => dispatch("getTweaks"),
    setTweak: (...args) => dispatch("setTweak", ...args),
    getRemixHash: () => dispatch("getRemixHash"),
    applyRemixHash: (...args) => dispatch("applyRemixHash", ...args),
    loadGhost: (...args) => dispatch("loadGhost", ...args),
    clearGhost: () => dispatch("clearGhost"),
    getGhostState: () => dispatch("getGhostState"),
    joinRoom: (...args) => dispatch("joinRoom", ...args),
    leaveRoom: () => dispatch("leaveRoom"),
    getRoomState: () => dispatch("getRoomState"),
    getBackend: () => dispatch("getBackend"),
    onPick(callback) {
      if (typeof callback !== "function") throw TypeError("Expected a pick callback");
      if (readyApi) {
        const unsubscribe = api().onPick(callback);
        cleanups.add(unsubscribe);
        return () => {
          if (cleanups.delete(unsubscribe)) unsubscribe();
        };
      }
      if (!rpcPort) throw Error("Await viewer.ready before use");
      const first = eventListeners.pick.size === 0;
      eventListeners.pick.add(callback);
      if (first) rpcCall("subscribePick").catch(() => {});
      const unsubscribe = () => {
        if (!eventListeners.pick.delete(callback)) return;
        if (eventListeners.pick.size === 0 && rpcPort && !disposed) {
          rpcCall("unsubscribePick").catch(() => {});
        }
      };
      cleanups.add(unsubscribe);
      return () => {
        if (cleanups.delete(unsubscribe)) unsubscribe();
      };
    },
    onEvent(name, callback) {
      if (typeof callback !== "function") throw TypeError("Expected an event callback");
      if (readyApi && frame.contentWindow) {
        const win = frame.contentWindow;
        const domEvent = "flint-" + name;
        const handler = (ev) => callback(ev.detail);
        win.addEventListener(domEvent, handler);
        const unsub = () => win.removeEventListener(domEvent, handler);
        cleanups.add(unsub);
        return () => {
          if (cleanups.delete(unsub)) unsub();
        };
      }
      const bucket = eventListeners[name];
      if (!bucket) throw Error("Unsupported viewer event: " + name);
      bucket.add(callback);
      const unsub = () => bucket.delete(callback);
      cleanups.add(unsub);
      return () => {
        if (cleanups.delete(unsub)) unsub();
      };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      rejectReady?.(createAbortError("Viewer disposed"));
      for (const [, entry] of pendingRpc) entry.reject(createAbortError("Viewer disposed"));
      pendingRpc.clear();
      cleanups.forEach((unsubscribe) => {
        try {
          unsubscribe();
        } catch {}
      });
      cleanups.clear();
      for (const bucket of Object.values(eventListeners)) bucket.clear();
      if (rpcPort) {
        try {
          rpcPort.postMessage({ type: "flint-disconnect" });
          rpcPort.close();
        } catch {}
        rpcPort = null;
      }
      readyApi = null;
      frame.remove();
    },
  };
}

const BaseHTMLElement = typeof HTMLElement !== "undefined" ? HTMLElement : class {};

export class FlintStageElement extends BaseHTMLElement {
  static get observedAttributes() {
    return [
      "src",
      "poster",
      "aspect",
      "title",
      "controls",
      "tweaks",
      "remix",
      "ghost",
      "room",
      "relay",
      "backend",
      "pause-offscreen",
      "loading",
    ];
  }

  constructor() {
    super();
    this._viewer = null;
    this._mounted = false;
    this._inViewport = false;
    this._io = null;
    this._ro = null;
    this._readyPromise = null;
    this._resolveReady = null;
    this._rejectReady = null;
    if (typeof this.attachShadow === "function") {
      this._shadow = this.attachShadow({ mode: "open" });
      this._renderShell();
    }
  }

  get ready() {
    if (!this._readyPromise) {
      this._readyPromise = new Promise((resolve, reject) => {
        this._resolveReady = resolve;
        this._rejectReady = reject;
      });
      this._readyPromise.catch(() => {});
    }
    return this._readyPromise;
  }

  get viewer() {
    return this._viewer;
  }

  _renderShell() {
    if (!this._shadow) return;
    this._shadow.innerHTML = `
      <style>
        :host {
          display: block;
          position: relative;
          width: 100%;
          aspect-ratio: var(--flint-aspect, 16 / 9);
          min-height: 180px;
          overflow: hidden;
          border-radius: var(--flint-radius, 12px);
          background: #0c171b;
          color: #f3e5cd;
          font-family: system-ui, -apple-system, sans-serif;
        }
        .stage-shell {
          position: relative;
          width: 100%;
          height: 100%;
        }
        .frame-host {
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
        }
        .poster-layer {
          position: absolute;
          inset: 0;
          display: flex;
          align-items: center;
          justify-content: center;
          background: radial-gradient(ellipse at 50% 42%, #1b363b, #0c171b 70%);
          transition: opacity 220ms ease;
          z-index: 2;
        }
        .poster-layer.hidden {
          opacity: 0;
          pointer-events: none;
        }
        .poster-img {
          position: absolute;
          inset: 0;
          width: 100%;
          height: 100%;
          object-fit: cover;
        }
        .poster-badge {
          position: relative;
          z-index: 3;
          padding: 8px 16px;
          border-radius: 999px;
          background: rgba(12, 23, 27, 0.78);
          border: 1px solid rgba(255, 156, 74, 0.55);
          color: #f3e5cd;
          font-size: 13px;
          cursor: pointer;
          backdrop-filter: blur(6px);
        }
      </style>
      <div class="stage-shell">
        <div class="frame-host" part="frame"></div>
        <div class="poster-layer" part="poster">
          <img class="poster-img" alt="" hidden />
          <button type="button" class="poster-badge">Interactive 3D · Loading</button>
        </div>
      </div>
    `;
    this._frameHost = this._shadow.querySelector(".frame-host");
    this._posterLayer = this._shadow.querySelector(".poster-layer");
    this._posterImg = this._shadow.querySelector(".poster-img");
    this._posterBadge = this._shadow.querySelector(".poster-badge");
    this._posterBadge?.addEventListener("click", () => {
      if (!this._mounted) this._bootViewer();
    });
  }

  _syncPresentation() {
    const aspect = parseAspectRatio(this.getAttribute("aspect") || "16/9");
    if (aspect) this.style?.setProperty("--flint-aspect", aspect);
    else this.style?.removeProperty("--flint-aspect");

    const poster = this.getAttribute("poster");
    if (this._posterImg) {
      if (poster) {
        this._posterImg.src = poster;
        this._posterImg.alt = this.getAttribute("title") || "Flint 3D preview";
        this._posterImg.hidden = false;
      } else {
        this._posterImg.hidden = true;
      }
    }
  }

  connectedCallback() {
    this._syncPresentation();
    this._setupObservers();
    const loading = (this.getAttribute("loading") || "lazy").toLowerCase();
    if (loading === "eager" || typeof IntersectionObserver === "undefined") {
      this._bootViewer();
    }
  }

  disconnectedCallback() {
    this.dispose();
  }

  attributeChangedCallback(name, oldValue, newValue) {
    if (oldValue === newValue) return;
    if (name === "aspect" || name === "poster" || name === "title") {
      this._syncPresentation();
      return;
    }
    if (name === "ghost" && this._viewer && newValue) {
      Promise.resolve(this._viewer.loadGhost(newValue)).catch(() => {});
      return;
    }
    if (name === "room" && this._viewer) {
      if (newValue) {
        Promise.resolve(this._viewer.joinRoom(newValue, this.getAttribute("relay") || undefined)).catch(() => {});
      } else {
        Promise.resolve(this._viewer.leaveRoom()).catch(() => {});
      }
      return;
    }
    if (name === "src" && this._mounted) {
      this._teardownViewer();
      this._bootViewer();
    }
  }

  _setupObservers() {
    if (typeof IntersectionObserver !== "undefined" && !this._io) {
      this._io = new IntersectionObserver(
        (entries) => {
          const entry = entries[entries.length - 1];
          if (!entry) return;
          this._inViewport = entry.isIntersecting;
          if (entry.isIntersecting && !this._mounted && this.getAttribute("src")) {
            this._bootViewer();
            return;
          }
          const pauseOffscreen = this.getAttribute("pause-offscreen") !== "false";
          if (pauseOffscreen && this._viewer) {
            Promise.resolve(entry.isIntersecting ? this._viewer.resume() : this._viewer.pause()).catch(() => {});
          }
        },
        { rootMargin: "200px 0px" },
      );
      this._io.observe(this);
    }

    if (typeof ResizeObserver !== "undefined" && !this._ro) {
      this._ro = new ResizeObserver((entries) => {
        const rect = entries[entries.length - 1]?.contentRect;
        if (!rect) return;
        this.dispatchEvent?.(
          new CustomEvent("flint-resize", { detail: { width: rect.width, height: rect.height } }),
        );
      });
      this._ro.observe(this);
    }
  }

  _bootViewer() {
    const src = this.getAttribute("src");
    if (!src || !this._frameHost || this._mounted) return;
    this._mounted = true;
    const readyPromise = this.ready;
    void readyPromise;
    const remixAttr = this.hasAttribute("remix") ? this.getAttribute("remix") || "true" : null;
    const viewer = mountFlint(this._frameHost, src, {
      title: this.getAttribute("title") || "Flint 3D stage",
      controls: this.getAttribute("controls"),
      tweaks: this.getAttribute("tweaks"),
      remix: remixAttr,
      ghost: this.getAttribute("ghost"),
      room: this.getAttribute("room"),
      relay: this.getAttribute("relay"),
      backend: this.getAttribute("backend"),
    });
    this._viewer = viewer;

    viewer.ready
      .then(() => {
        this._posterLayer?.classList.add("hidden");
        const pauseOffscreen = this.getAttribute("pause-offscreen") !== "false";
        if (pauseOffscreen && this._io && !this._inViewport) {
          Promise.resolve(viewer.pause()).catch(() => {});
        }
        try {
          viewer.onPick((hit) => {
            this.dispatchEvent?.(new CustomEvent("flint-pick", { detail: hit, bubbles: true }));
          });
          viewer.onEvent("tweak-change", (detail) => {
            this.dispatchEvent?.(new CustomEvent("flint-tweak-change", { detail, bubbles: true }));
          });
        } catch {}
        this._resolveReady?.(viewer);
        this.dispatchEvent?.(new CustomEvent("flint-ready", { detail: { viewer }, bubbles: true }));
      })
      .catch((error) => {
        if (this._posterBadge) this._posterBadge.textContent = "Preview unavailable";
        this._rejectReady?.(error);
        this.dispatchEvent?.(new CustomEvent("flint-error", { detail: error?.message || String(error), bubbles: true }));
      });
  }

  _teardownViewer() {
    if (this._viewer) {
      this._viewer.dispose();
      this._viewer = null;
    }
    this._mounted = false;
    this._posterLayer?.classList.remove("hidden");
    this._readyPromise = null;
    this._resolveReady = null;
    this._rejectReady = null;
  }

  pause() {
    return this._viewer ? Promise.resolve(this._viewer.pause()) : Promise.resolve(false);
  }

  resume() {
    return this._viewer ? Promise.resolve(this._viewer.resume()) : Promise.resolve(false);
  }

  call(method, ...args) {
    if (!this._viewer) return Promise.reject(Error("Stage is not mounted yet"));
    return Promise.resolve(this._viewer.call(method, ...args));
  }

  setView(...args) {
    return this.call("setView", ...args);
  }

  setTweak(name, value) {
    return this.call("setTweak", name, value);
  }

  getRemixHash() {
    return this.call("getRemixHash");
  }

  loadGhost(payload) {
    return this.call("loadGhost", payload);
  }

  joinRoom(code, relayUrl) {
    return this.call("joinRoom", code, relayUrl);
  }

  leaveRoom() {
    return this.call("leaveRoom");
  }

  getRoomState() {
    return this.call("getRoomState");
  }

  getBackend() {
    return this.call("getBackend");
  }

  dispose() {
    this._io?.disconnect();
    this._io = null;
    this._ro?.disconnect();
    this._ro = null;
    this._teardownViewer();
  }
}

export function registerFlintStage(tagName = "flint-stage") {
  if (typeof customElements !== "undefined" && !customElements.get(tagName)) {
    customElements.define(tagName, FlintStageElement);
  }
  return FlintStageElement;
}

registerFlintStage();
