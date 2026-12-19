/*
 * Flint BIM Studio v5.0 — Offline-First PWA Service Worker (`flint-bim-v5`)
 * Enables 100% air-gapped desktop & tablet execution with Cache-First WASM/WebGPU
 * assets and Stale-While-Revalidate app shell precaching.
 */
"use strict";

const CACHE_NAME = "flint-bim-v100.0";

const CORE_PRECACHE = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./flint_bim.wasm",
  "./bim_io.js",
  "./bim_worker.js",
  "./bim_ids_cad.js",
  "./bim_gpu_compute.js",
  "./bim_twin_collab.js",
  "./bim_sheets_hlr.js",
  "./bim_agent_bench.js",
  "./bim_author_revit.js",
  "./bim_revit_arch_dynamo.js",
  "./bim_mep_draft_phase.js",
  "./bim_enterprise_field.js",
  "./bim_copilot_v20.js",
  "./bim_v20_studio.js",
  "./bim_civil_physics_v40.js",
  "./bim_dfma_finance_v60.js",
  "./bim_ai_city_v80.js",
  "./bim_sovereign_v100.js",
  "./bim_v100_hub.js",
  "./bim_v5_app.js",
];

const OPTIONAL_PRECACHE = [
  "./bim_physics_sim.js",
  "./bim_cad_csg.js",
  "./bim_webgpu_accel.js",
  "/tools/sketch_wasm_math.js",
  "/tools/sketch_stream.js",
  "/tools/sketch_meshlets.js",
  "/tools/sketch_megabuffer.js",
  "/tools/sketch_visbuffer.js",
  "/tools/sketch_webgpu.js",
];

async function cacheUrlsResilient(cache, urls) {
  await Promise.allSettled(
    urls.map(async (url) => {
      try {
        const req = new Request(url, { cache: "reload" });
        const res = await fetch(req);
        if (res && res.ok) {
          await cache.put(url, res);
        }
      } catch (_) {
        // Optional or offline asset; skip without failing SW install
      }
    })
  );
}

self.addEventListener("install", (event) => {
  event.waitUntil(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      await cacheUrlsResilient(cache, CORE_PRECACHE);
      await cacheUrlsResilient(cache, OPTIONAL_PRECACHE);
      await self.skipWaiting();
    })()
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    (async () => {
      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((k) => k !== CACHE_NAME && k.startsWith("flint-bim-"))
          .map((k) => caches.delete(k))
      );
      await self.clients.claim();
    })()
  );
});

function isCacheFirstAsset(pathname) {
  return (
    pathname.endsWith(".wasm") ||
    pathname.endsWith(".splat") ||
    pathname.endsWith(".ktx2") ||
    pathname.includes("/tools/sketch_")
  );
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Cache-First strategy for WASM kernel & WebGPU engine scripts
  if (isCacheFirstAsset(url.pathname)) {
    event.respondWith(
      (async () => {
        const cache = await caches.open(CACHE_NAME);
        const cached = await cache.match(req);
        if (cached) return cached;
        try {
          const fresh = await fetch(req);
          if (fresh && fresh.ok) cache.put(req, fresh.clone());
          return fresh;
        } catch (err) {
          return new Response("Offline asset unavailable", { status: 503 });
        }
      })()
    );
    return;
  }

  // Network-First with Offline Cache Fallback for HTML shell, BIM JS modules & manifest
  event.respondWith(
    (async () => {
      const cache = await caches.open(CACHE_NAME);
      try {
        const fresh = await fetch(req);
        if (fresh && fresh.ok) cache.put(req, fresh.clone());
        return fresh;
      } catch (_err) {
        const cached = await cache.match(req);
        if (cached) return cached;
        if (req.mode === "navigate") {
          const fallback = await cache.match("./index.html");
          if (fallback) return fallback;
        }
        return new Response("Flint BIM Studio offline — resource not cached", { status: 503 });
      }
    })()
  );
});

self.addEventListener("message", (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "SKIP_WAITING") {
    self.skipWaiting();
  } else if (msg.type === "CACHE_STATUS" && event.ports && event.ports[0]) {
    caches
      .open(CACHE_NAME)
      .then((c) => c.keys())
      .then((keys) => {
        event.ports[0].postMessage({
          cacheName: CACHE_NAME,
          cachedCount: keys.length,
          urls: keys.map((k) => k.url),
        });
      })
      .catch(() => {
        event.ports[0].postMessage({ cacheName: CACHE_NAME, cachedCount: 0, urls: [] });
      });
  }
});
