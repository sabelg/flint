/*
 * Flint BIM Studio v5.0 — Dedicated OpenBIM Parsing & `.flbim` Streaming Web Worker
 * (examples/flint_bim/bim_worker.js)
 *
 * Parses ISO 10303-21 `.ifc`, IFC5 `.ifcx`, ASCII `.dxf`, binary `.flbim`, and `.splat`
 * completely off the main thread using transferable ArrayBuffers (`postMessage(..., [buf])`)
 * and progressive chunk status updates so the WebGPU 60 fps render loop never stalls.
 */
"use strict";

if (typeof importScripts === "function") {
  importScripts("./bim_io.js");
}

const _decoder = typeof TextDecoder !== "undefined" ? new TextDecoder("utf-8") : null;

function decodeBufferChunked(arrayBuffer, onProgress, id, filename) {
  const bytes = new Uint8Array(arrayBuffer);
  const total = bytes.byteLength;
  if (!_decoder) {
    let out = "";
    for (let i = 0; i < total; i++) out += String.fromCharCode(bytes[i]);
    return out;
  }
  // Small files decode in a single pass
  const CHUNK_BYTES = 2 * 1024 * 1024; // 2 MiB chunks
  if (total <= CHUNK_BYTES) {
    if (onProgress) {
      self.postMessage({
        id,
        type: "progress",
        stage: "decode",
        percent: 12,
        label: `Decoding ${filename} (${(total / 1024).toFixed(1)} KB)…`,
      });
    }
    return _decoder.decode(bytes);
  }
  // Large files decode progressively with streaming UTF-8 decoder & progress events
  let text = "";
  let offset = 0;
  while (offset < total) {
    const end = Math.min(total, offset + CHUNK_BYTES);
    const isLast = end >= total;
    text += _decoder.decode(bytes.subarray(offset, end), { stream: !isLast });
    offset = end;
    if (onProgress) {
      const pct = 5 + Math.round((offset / total) * 15);
      self.postMessage({
        id,
        type: "progress",
        stage: "decode",
        percent: pct,
        label: `Streaming ${filename} (${(offset / (1024 * 1024)).toFixed(1)} / ${(total / (1024 * 1024)).toFixed(1)} MB)…`,
      });
    }
  }
  return text;
}

function handleWorkerMessage(ev) {
  const msg = ev.data || {};
  const id = msg.id;
  const cmd = msg.cmd || "parse";
  const IO = (typeof globalThis !== "undefined" ? globalThis : self).FlintBimIO;

  if (!IO) {
    self.postMessage({ id, type: "error", message: "FlintBimIO failed to load inside bim_worker.js" });
    return;
  }

  const sendProgress = (stage, percent, label) => {
    self.postMessage({ id, type: "progress", stage, percent, label });
  };

  try {
    if (cmd === "ping") {
      self.postMessage({ id, type: "pong", ready: true, version: IO.FLBIM_VERSION });
      return;
    }

    if (cmd === "encodeFlbim") {
      sendProgress("encode", 30, "Encoding columnar zero-copy .flbim slabs…");
      const flbim = IO.encodeFlbim(msg.elems || [], msg.crs || null, msg.meta || null);
      sendProgress("done", 100, `Encoded ${flbim.byteLength} bytes`);
      const outBuf = flbim.buffer.byteLength === flbim.byteLength
        ? flbim.buffer
        : flbim.buffer.slice(flbim.byteOffset, flbim.byteOffset + flbim.byteLength);
      self.postMessage({
        id,
        type: "encoded",
        flbimBuffer: outBuf,
        bytes: flbim.byteLength,
      }, [outBuf]);
      return;
    }

    if (cmd === "decodeFlbim") {
      sendProgress("decode", 40, "Validating .flbim header & CRC-32…");
      const dec = IO.decodeFlbim(msg.buffer);
      sendProgress("done", 100, `Decoded ${dec.elems.length} elements in ${dec.decodeMs.toFixed(1)} ms`);
      self.postMessage({
        id,
        type: "decoded",
        elems: dec.elems,
        crs: dec.crs,
        meta: dec.meta,
        header: dec.header,
        decodeMs: dec.decodeMs,
        bytes: dec.bytes,
        crcValid: dec.crcValid,
      });
      return;
    }

    if (cmd === "sample") {
      const preset = msg.presetName || IO.CANONICAL_SAMPLE_PRESETS[0];
      sendProgress("sample", 15, `Synthesizing canonical STEP sample: ${preset}…`);
      const stepText = IO.buildCanonicalSampleIFC(preset);
      const parsed = IO.parseIFC(stepText, `${preset}.ifc`, {
        onProgress: (p) => sendProgress(p.stage, p.percent, p.label),
      });
      sendProgress("encode", 90, "Packing zero-copy .flbim transfer buffer…");
      const flbim = IO.encodeFlbim(parsed.elems, parsed.crs, {
        modelName: preset,
        sourceFormat: "ifc",
        stats: parsed.stats,
      });
      const outBuf = flbim.buffer.byteLength === flbim.byteLength
        ? flbim.buffer
        : flbim.buffer.slice(flbim.byteOffset, flbim.byteOffset + flbim.byteLength);
      sendProgress("done", 100, `Ready: ${parsed.elems.length} elements`);
      self.postMessage({
        id,
        type: "parsed",
        format: "ifc",
        filename: `${preset}.ifc`,
        stats: parsed.stats,
        crs: parsed.crs,
        flbimBuffer: outBuf,
        bytes: flbim.byteLength,
      }, [outBuf]);
      return;
    }

    // Default command: "parse"
    const filename = msg.filename || "model.ifc";
    const format = (msg.format || "ifc").toLowerCase();
    const rawBuf = msg.buffer;

    if (format === "flbim") {
      sendProgress("verify", 45, `Verifying binary .flbim stream (${filename})…`);
      const dec = IO.decodeFlbim(rawBuf);
      if (!dec.crcValid) {
        self.postMessage({ id, type: "error", message: `CRC-32 mismatch in ${filename}` });
        return;
      }
      sendProgress("done", 100, `Verified ${dec.elems.length} elements (${(dec.bytes / 1024).toFixed(1)} KB)`);
      // Transfer the verified ArrayBuffer straight back zero-copy
      self.postMessage({
        id,
        type: "parsed",
        format: "flbim",
        filename,
        stats: dec.meta.stats || { elementCount: dec.elems.length },
        crs: dec.crs,
        flbimBuffer: rawBuf,
        bytes: dec.bytes,
        crcValid: true,
      }, [rawBuf]);
      return;
    }

    if (format === "splat") {
      sendProgress("splat", 40, `Unpacking 3DGS .splat point cloud (${filename})…`);
      const sp = IO.parseSplat(rawBuf);
      const outBuf = sp.data.buffer;
      sendProgress("done", 100, `Unpacked ${sp.count} Gaussian splats`);
      self.postMessage({
        id,
        type: "parsed",
        format: "splat",
        filename,
        splatBuffer: outBuf,
        splatCount: sp.count,
      }, [outBuf]);
      return;
    }

    const text = typeof msg.text === "string"
      ? msg.text
      : decodeBufferChunked(rawBuf, true, id, filename);

    let parsed;
    if (format === "ifcx" || format === "json") {
      sendProgress("parse", 40, `Parsing IFC5 .ifcx ECS JSON (${filename})…`);
      parsed = IO.parseIFCX(text, filename);
    } else if (format === "dxf") {
      sendProgress("parse", 40, `Extruding 2D DXF floorplan (${filename})…`);
      parsed = IO.parseDXF(text, filename);
    } else {
      parsed = IO.parseIFC(text, filename, {
        onProgress: (p) => sendProgress(p.stage, p.percent, p.label),
      });
    }

    sendProgress("encode", 90, `Packing ${parsed.elems.length} elements into zero-copy .flbim…`);
    const flbim = IO.encodeFlbim(parsed.elems, parsed.crs, {
      modelName: filename,
      sourceFormat: format,
      stats: parsed.stats,
    });
    const outBuf = flbim.buffer.byteLength === flbim.byteLength
      ? flbim.buffer
      : flbim.buffer.slice(flbim.byteOffset, flbim.byteOffset + flbim.byteLength);

    sendProgress("done", 100, `Parsed ${parsed.elems.length} elements in ${parsed.parseMs.toFixed(1)} ms`);
    self.postMessage({
      id,
      type: "parsed",
      format,
      filename,
      stats: parsed.stats,
      crs: parsed.crs,
      flbimBuffer: outBuf,
      bytes: flbim.byteLength,
    }, [outBuf]);
  } catch (err) {
    self.postMessage({
      id,
      type: "error",
      message: err && err.message ? err.message : String(err),
      stack: err && err.stack ? err.stack : "",
    });
  }
}

if (typeof self !== "undefined") {
  self.onmessage = handleWorkerMessage;
}
