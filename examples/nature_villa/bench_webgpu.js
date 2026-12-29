// Injected into both local demo pages. No timestamp queries in the wall-time trials.
const startDevice = GPUAdapter.prototype.requestDevice;
GPUAdapter.prototype.requestDevice = function (opt = {}) {
  window.benchGPU = [this.info.vendor, this.info.architecture, this.info.description];
  const features = new Set(opt.requiredFeatures || []);
  features.add("timestamp-query");
  return startDevice.call(this, { ...opt, requiredFeatures: [...features] });
};
function stats(arr) {
  const a = arr.slice().sort((x, y) => x - y);
  if (!a.length) return null;
  return {
    avg: a.reduce((s, x) => s + x, 0) / a.length,
    p50: (a[(a.length - 1) >> 1] + a[a.length >> 1]) / 2,
    p95: a[Math.ceil(a.length * 0.95) - 1],
    max: a[a.length - 1],
  };
}
// Keep presentation copies separate from a frame's render/compute span.
// Chrome exposes timestamps on passes. Bracket each copy with two empty
// compute passes in the GPU replay only. Report the interval between them,
// which can also include driver scheduling and resource transitions.
let onBenchPresent = null;
function benchPresent(index, at) { onBenchPresent?.(index, at); }
function meter(device, frameCount = 160) {
  const copySet = device.createQuerySet({type:"timestamp", count: 640});
  let copies = 0;
  const chunks = Math.ceil(frameCount / 32);
  // Up to 32 passes per frame, 32 frames per resolve. Resolve into disjoint ranges.
  const sets = Array.from({ length: chunks }, () => device.createQuerySet({ type: "timestamp", count: 2048 }));
  const counts = [];
  const src = device.createBuffer({
    size: 16384 * chunks + 640 * 8,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
  });
  const read = device.createBuffer({
    size: 16384 * chunks + 640 * 8,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  let active = null,
    cursor = 0,
    frames = [],
    offset = 0;
  const restore = [];
  function intercept(proto, method, wrapper) {
    const base = proto[method];
    proto[method] = wrapper(base);
    restore.push(() => {
      proto[method] = base;
    });
  }
  intercept(GPUCommandEncoder.prototype, "copyTextureToTexture", base => function (...args) {
    if (this.label !== "Flint presentation") return base.apply(this, args);
    if (copies >= 160) throw Error("Too many presentation copies");
    const stamp = i => this.beginComputePass({label:"present-marker", timestampWrites:{
      querySet:copySet, beginningOfPassWriteIndex:i, endOfPassWriteIndex:i+1,
    }}).end();
    stamp(copies * 4);
    base.apply(this,args);
    stamp(copies * 4 + 2);
    copies++;
  });
  for (const method of ["beginRenderPass", "beginComputePass"]) {
    intercept(
      GPUCommandEncoder.prototype,
      method,
      (base) =>
        function (desc = {}) {
          if (!active) return base.call(this, desc);
          if (desc.timestampWrites || cursor > 2046) throw Error("Timestamp capacity exceeded");
          const index = cursor;
          cursor += 2;
          active.slots.push([offset + index, desc.label || method]);
          return base.call(this, {
            ...desc,
            timestampWrites: {
              querySet: sets[counts.length],
              beginningOfPassWriteIndex: index,
              endOfPassWriteIndex: index + 1,
            },
          });
        },
    );
  }
  for (const method of ["submit", "writeBuffer", "onSubmittedWorkDone"]) {
    intercept(
      GPUQueue.prototype,
      method,
      (base) =>
        function (...args) {
          if (active) active[method]++;
          return base.apply(this, args);
        },
    );
  }
  return {
    start() {
      active = { slots: [], submit: 0, writeBuffer: 0, onSubmittedWorkDone: 0 };
      frames.push(active);
    },
    stop() {
      active = null;
      if (frames.length % 32 === 0 || frames.length === frameCount) {
        counts.push(cursor);
        offset += 2048;
        cursor = 0;
      }
    },
    async collect(completed = null) {
      for (const f of restore) f();
      if (cursor || frames.length !== frameCount) throw Error("Wrong frame count");
      // Resolve after the entire sample. No extra submissions between frames.
      const e = device.createCommandEncoder();
      sets.forEach((q, i) => e.resolveQuerySet(q, 0, counts[i], src, 16384 * i));
      if (copies) e.resolveQuerySet(copySet, 0, copies * 4, src, 16384 * chunks);
      e.copyBufferToBuffer(src, 0, read, 0, 16384 * chunks + copies * 32);
      device.queue.submit([e.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(read.getMappedRange());
      const spans = [],
        work = [],
        gaps = [],
        evenGaps = [],
        oddGaps = [],
        passes = {},
        sample = [];
      let prev = 0n, pairBegin = 0n, pairActive = 0;
      const notify = createFlintGpuTimeline();
      const timeline = [];
      for (const [idx, f] of frames.entries()) {
        let begin = null,
          end = 0n,
          total = 0n;
        if (!f.slots.length || !f.submit) throw Error("Missing GPU work");
        for (const [i, name] of f.slots) {
          const a = t[i],
            b = t[i + 1];
          if (!a || b < a) throw Error("Invalid timestamps");
          if (begin === null || a < begin) begin = a;
          if (b > end) end = b;
          total += b - a;
          passes[name] = (passes[name] || 0) + Number(b - a) / 1e6 / frames.length;
        }
        const span = Number(end - begin) / 1e6,
          used = Number(total) / 1e6;
        if (completed) {
          if (idx % 2 === 0) {
            pairBegin = begin;
            pairActive = used;
          } else {
            const id = idx >> 1;
            const point = notify(id, pairBegin, end, pairActive + used, completed[id]);
            if (!point) throw Error("Invalid GPU/host timing sequence");
            timeline.push(point);
          }
        }
        spans.push(span);
        work.push(used);
        const gap = idx ? Number(begin - prev) / 1e6 : null;
        if (idx) {
          gaps.push(gap);
          (idx % 2 === 0 ? evenGaps : oddGaps).push(gap);
        }
        prev = end;
        sample.push([span, used, gap, f.submit, f.writeBuffer, f.onSubmittedWorkDone]);
      }
      const copyMs = Array.from({length:copies}, (_, j) => {
        const i = 2048 * chunks + j * 4;
        if (t[i+2]<t[i+1] || !t[i+1]) throw Error("Invalid copy markers");
        return Number(t[i+2]-t[i+1])/1e6;
      });
      copySet.destroy();
      read.unmap();
      sets.forEach((q) => q.destroy());
      src.destroy();
      read.destroy();
      const count = (k) => frames.reduce((s, f) => s + f[k], 0) / frames.length;
      return {
        gpu: stats(spans),
        active: stats(work),
        gap: stats(gaps),
        betweenPairs: stats(evenGaps),
        withinPairs: stats(oddGaps),
        submits: count("submit"),
        writes: count("writeBuffer"),
        internalWaits: count("onSubmittedWorkDone"),
        passes,
        sample,
        timeline, copyMs,
        gpuMeanWithCopies: (spans.reduce((a,b)=>a+b,0)+copyMs.reduce((a,b)=>a+b,0))/frameCount,
      };
    },
  };
}
// The same production queue policy drives both renderers. Completion latency
// starts after the last submission in a group. Frame latency includes the
// frame's own CPU work and waits for the same group callback.
async function measure(device, scheduler, draw, camera, details, reset, policy) {
  if (!device?.features.has("timestamp-query") || !crossOriginIsolated)
    throw Error("Need cross-origin isolation and hardware timestamp queries");
  const frames = 160,
    framesPerBatch = 2;
  async function phase(withGPU) {
    reset();
    // Seed both controllers from real pass durations. Resolve during warmup
    // so timing the wall pass requires no queries or buffer mappings.
    const calibration = meter(device, 32);
    await scheduler.runFrames(60, i => {
      if (i >= 28) calibration.start();
      draw(i);
      if (i >= 28) calibration.stop();
    }, { framesPerBatch, maxBatchesInFlight: 1 });
    const gpuActiveMs = (await calibration.collect()).active.p50;
    if (!(gpuActiveMs > 0)) throw Error("No GPU calibration sample");
    const counter = withGPU ? meter(device) : null;
    const pose = [],
      completion = [],
      completed = [],
      starts = [],
      latency = [],
      cpu = [];
    const presentations = [], delivered = [];
    onBenchPresent = (index, submitted) => {
      const row = { index, startToSubmit: submitted-starts[index] };
      presentations.push(row);
      // This is diagnostic latency from CPU frame start through copy
      // completion, excluding scanout. It never blocks the producer.
      delivered.push(device.queue.onSubmittedWorkDone().then(() => {
        row.startToCopyDone = performance.now()-starts[index];
      }));
    };
    const before = performance.now();
    const queue = await scheduler.runFrames(
      frames,
      (i) => {
        counter?.start();
        starts[i] = performance.now();
        draw(60 + i);
        cpu.push(performance.now() - starts[i]);
        counter?.stop();
        if (i % 20 === 0) pose.push(Array.from(camera.subarray(16, 29)));
      },
      {
        framesPerBatch,
        ...policy, gpuActiveMs,
        onComplete(first, count, ms, now) {
          completed[first >> 1] = now;
          completion[first >> 1] = ms;
          for (let j = first; j < first + count; j++) latency[j] = now - starts[j];
        },
      },
    );
    await Promise.all(delivered);
    onBenchPresent = null;
    const elapsed = (performance.now() - before) / frames;
    if (!pose.some((p) => p[3] !== pose[0][3])) throw Error("Static camera");
    const report = { elapsed, queue, pose, details: details(), gpuActiveMs, presentations,
      presentationLatency:stats(presentations.map(v=>v.startToCopyDone)),
      renderDrainMs: completed.at(-1)-before, finalPresentDrainMs: before+elapsed*frames-completed.at(-1),
      scheduling: scheduler.getSchedulingStats(), completionTrace: completion };
    if (counter) return { ...report, ...(await counter.collect(completed)) };
    return {
      ...report,
      cpu: stats(cpu),
      completion: stats(completion),
      latency: stats(latency),
      cpuTrace: cpu,
      latencyTrace: latency,
    };
  }
  const wall = await phase(false);
  const trace = await phase(true);
  return { adapter: window.benchGPU, wall, trace };
}
