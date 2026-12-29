// No browser or GPU required. Resolve fences by hand to test actual backpressure.
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const { createFlintFrameScheduler, createFlintGpuTimeline } = createRequire(import.meta.url)("../../tools/sketch_webgpu.js");
const turn = () => new Promise((resolve) => setImmediate(resolve));
const frames = [],
  fences = [],
  completed = [],
  display = new Map();
let next = 0;
const clock = {
  performance,
  requestAnimationFrame(fn) {
    display.set(++next, fn);
    return next;
  },
  cancelAnimationFrame(id) {
    display.delete(id);
  },
};
function tick(now) {
  assert.equal(display.size, 1);
  const [id, fn] = [...display][0];
  display.delete(id);
  fn(now);
}
const driver = createFlintFrameScheduler(
  {
    onSubmittedWorkDone() {
      return new Promise((resolve) => fences.push(resolve));
    },
  },
  clock,
);
const run = driver.runFrames(11, (i) => frames.push(i), {
  onComplete(first, count, ms) {
    assert(ms >= 0);
    completed.push([first, count]);
  },
});
assert.equal(fences.length, 3);
assert.equal(frames.length, 6);
assert.throws(() => driver.startFrameLoop(() => {}), /active/);
await assert.rejects(
  driver.runFrames(1, () => {}),
  /active/,
);
fences[1]();
await turn();
assert.equal(frames.length, 6, "only the oldest fence may release the producer");
fences[0]();
await turn();
assert.equal(frames.length, 10);
fences[2]();
await turn();
assert.deepEqual(
  frames,
  Array.from({ length: 11 }, (_, i) => i),
);
assert.equal(fences.length, 6);
let done = false;
run.then(() => {
  done = true;
});
for (const resolve of fences.slice(3, 5)) resolve();
await turn();
assert.equal(done, false, "must include final drain");
fences[5]();
assert.deepEqual(await run, { frames: 11, batches: 6, peakBatches: 3 });
assert.deepEqual(completed.at(-1), [10, 1]);
assert.equal(completed.length, 6);

const ticks = [];
const stop = driver.startFrameLoop((now) => {
  ticks.push(now);
  return ticks.length < 2;
});
tick(101);
tick(118);
assert.deepEqual(ticks, [101, 118]);
assert.equal(display.size, 0);
assert.equal(fences.length, 6, "interactive loop inserted a queue wait");
driver.startFrameLoop(() => {});
stop(); // A stale handle cannot stop a newer loop.
assert.equal(display.size, 1);
driver.dispose();
assert.equal(display.size, 0);
assert.throws(() => driver.startFrameLoop(() => {}), /disposed/);
await assert.rejects(
  driver.runFrames(1, () => {}),
  /disposed/,
);

let drain = 0;
const reuse = createFlintFrameScheduler({
  async onSubmittedWorkDone() {
    drain++;
  },
});
for (const bad of [0, 1.1, -1, NaN, Infinity, 1000]) {
  await assert.rejects(
    reuse.runFrames(1, () => {}, { framesPerBatch: bad }),
    RangeError,
  );
  await assert.rejects(
    reuse.runFrames(1, () => {}, { maxBatchesInFlight: bad }),
    RangeError,
  );
}
assert.equal((await reuse.runFrames(0, () => assert.fail())).frames, 0);
assert.equal(drain, 0);
await assert.rejects(
  reuse.runFrames(3, (i) => {
    if (i === 1) throw Error("encode");
  }),
  /encode/,
);
assert.equal(drain, 1, "partial work must drain on error");
await assert.rejects(
  reuse.runFrames(3, async () => {}),
  /synchronous/,
);
await assert.rejects(
  reuse.runFrames(3, async () => { throw new Error("async draw failed"); }),
  /async draw failed/,
);
const abort = new AbortController();
await assert.rejects(
  reuse.runFrames(
    100,
    (i) => {
      if (i === 2) abort.abort();
    },
    { signal: abort.signal },
  ),
  { name: "AbortError" },
);
assert.equal((await reuse.runFrames(3, () => {})).batches, 2);
const lost = createFlintFrameScheduler({
  async onSubmittedWorkDone() {
    throw Error("lost");
  },
});
await assert.rejects(
  lost.runFrames(32, () => {}),
  /lost/,
);
console.log("PASS WebGPU FIFO limits, partial batches, error recovery, display pacing and disposal");

// The GPU and host clocks have unrelated origins. An increase in callback
// spacing need not imply an increase in pass duration.
const observe = createFlintGpuTimeline();
const base = 1n << 61n;
assert.equal(observe(1, base, base + 2_000_000n, 1.5, 100).deliveryDeltaMs, null);
assert.deepEqual(observe(2, base + 3_000_000n, base + 6_000_000n, 2, 107), {
  sequence: 2, activeMs: 2, spanMs: 3, gpuIntervalMs: 4, notificationIntervalMs: 7,
  deliveryDeltaMs: 3, gapMs: 1, busyFraction: 0.5,
});
assert.equal(observe(1, base, base + 1n, 1, 108), null);
assert.equal(observe(3, base, base - 1n, 1, 109), null);
assert.equal(observe(4, base + 9_000_000n, base + 10_000_000n, 1, 109).busyFraction, null);
assert.equal(observe(5, 1n, 2n, 0.000001, 110).gpuIntervalMs, null, "reset GPU clock");
assert.equal(observe(6, 3n, 4n, 0.000001, 111).gapMs, 0.000001);
for (const opts of [
  { minBatchesInFlight: 0 }, { minBatchesInFlight: 4 }, { targetLatencyMs: NaN },
  { targetLatencyMs: 0 }, { gpuActiveMs: Infinity }, { gpuActiveMs: -1 },
]) await assert.rejects(reuse.runFrames(1, () => {}, opts), RangeError);

// Resolve only one fence at a time. The driver cannot borrow frames from
// the uncompleted half of an older batch, even when retiring a short tail.
async function simulate(opts, durations, count = 103) {
  const events = [], reports = [];
  let now = 0, admitted = 0, retired = 0, peak = 0, finished = false;
  const q = {
    onSubmittedWorkDone() {
      const end = admitted;
      return new Promise(resolve => events.push({end, resolve}));
    },
  };
  const scheduler = createFlintFrameScheduler(q, { performance: { now: () => now } });
  const run = scheduler.runFrames(count, i => {
    assert.equal(admitted++, i);
    peak = Math.max(peak, admitted - retired);
    assert(peak <= (opts.framesPerBatch ?? 2) * (opts.maxBatchesInFlight ?? 3));
  }, {...opts, onComplete(first, n, ms, at) {
    reports.push([first, n, ms]);
    assert.equal(at, now);
  }});
  run.then(() => { finished = true; }, () => { finished = true; });
  let step = 0;
  while (!finished) {
    assert(events.length > 0, "producer stalled");
    const e = events.shift();
    retired = e.end;
    now += durations(step++);
    e.resolve();
    await turn();
  }
  const result = await run;
  assert.equal(retired, count);
  assert.equal(reports.length, result.batches);
  assert.equal(events.length, 0);
  assert.equal(reports.reduce((sum, [,n]) => sum + n, 0), count);
  const stats = scheduler.getSchedulingStats();
  assert.equal(stats.completions, result.batches);
  assert.equal(step, stats.midpointFences + result.batches);
  return stats;
}
const pressure = await simulate({gpuActiveMs:4, targetLatencyMs:12}, i => i < 12 ? 8 : 1);
assert.equal(pressure.minimumUsed, 2);
assert(pressure.increases > 0 && pressure.reductions > 0);
assert.equal(pressure.limit, 3);
const paced = await simulate({gpuActiveMs:0.2}, () => 2);
assert(paced.pacedBatches > 0 && paced.midpointFences >= paced.pacedBatches);
assert.equal(paced.minimumUsed, 3);
assert((await simulate({gpuActiveMs:0.2, framesPerBatch:5}, () => 3, 127)).pacedBatches > 0);
assert.equal((await simulate({gpuActiveMs:0.2, framesPerBatch:1}, () => 3)).midpointFences, 0);
assert.equal((await simulate({maxBatchesInFlight:1}, () => 4)).limit, 1);
const fixed = await simulate({maxBatchesInFlight:4, adaptive:false, pacing:false}, () => 12);
assert.equal(fixed.limit,4);
assert.equal(fixed.midpointFences,0);
assert.equal((await simulate({}, () => 9)).minimumUsed, 2, "latency-only fallback");
assert.equal((await simulate({gpuActiveMs:1}, i => i === 2 ? 7 : 2)).reductions, 0);
assert.equal((await simulate({pacing:false, gpuActiveMs:0.2}, () => 2)).midpointFences, 0);
assert.equal((await simulate({adaptive:false, gpuActiveMs:4}, () => 9)).minimumUsed, 3);

// A midpoint can fail even if the final fence succeeds. Drain submitted
// work before returning the error, then allow another run on this scheduler.
let issued = 0, rejected = false, outstanding = 0, queueTime = 0;
const failingMidpoint = createFlintFrameScheduler({
  async onSubmittedWorkDone() {
    const mid = issued % 2 === 1;
    outstanding++;
    await Promise.resolve();
    outstanding--;
    queueTime += 2;
    if (mid && !rejected) {
      rejected = true;
      throw new Error("midpoint failed");
    }
  },
}, { performance: { now: () => queueTime } });
await assert.rejects(failingMidpoint.runFrames(100, () => { issued++; }, {gpuActiveMs:0.1}), /midpoint failed/);
assert.equal(outstanding, 0);
assert(issued < 100);
assert.equal((await failingMidpoint.runFrames(2, () => { issued++; })).frames, 2);

// GPU readback can precede or follow the host callback. Late maps from an
// earlier run cannot publish a timing on the next run.
let hostMs = 1, latest = null;
const joined = createFlintFrameScheduler(
  { async onSubmittedWorkDone() { hostMs += 5; } },
  { performance: { now: () => hostMs } },
  () => latest,
);
let deferred;
await joined.runFrames(6, i => {
  const sink = joined.captureEndpoint();
  if (i % 2 === 0) assert.equal(sink, null);
  else if (i === 5) deferred = sink;
  else {
    latest = {activeMs:1};
    sink(BigInt(i) * 2_000_000n, BigInt(i) * 2_000_000n + 1_000_000n, 1);
  }
}, { maxBatchesInFlight:1 });
assert.equal(joined.getSchedulingStats().gpuActiveMs, 1);
assert.equal(joined.getSchedulingStats().gpuCompletion.deliveryDeltaMs, 1);
deferred(10_000_000n, 11_000_000n, 1);
assert.equal(joined.getSchedulingStats().gpuCompletion.sequence, 2);
await joined.runFrames(1, () => {});
assert.equal(joined.getSchedulingStats().gpuCompletion, null);
console.log("PASS GPU and notification timelines, adaptive depth, pacing and fixed mode");

// Callback pressure is independent of how small the warmup passes were.
const congested = { gpuActiveMs:0.2, targetLatencyMs:12, pacing:false, contentionControl:true };
const throttle = await simulate(congested, i => i < 8 ? 7 : 1);
assert.equal(throttle.minimumUsed,2);
assert.equal(throttle.limit,3);
assert.equal(throttle.contentionReductions,1);
assert.equal((await simulate({...congested,adaptive:false}, () => 7)).contentionReductions,0);
assert.equal((await simulate(congested, i => i===8 ? 8 : 1)).contentionReductions,0);

const { createFlintPresentationContext } = createRequire(import.meta.url)("../../tools/sketch_webgpu.js");
globalThis.GPUTextureUsage = {RENDER_ATTACHMENT:16, COPY_SRC:1, COPY_DST:2};
const animations = new Map(), alarms = new Map(), presented = [], textures = [];
let id = 0, acquisitions = 0, displayTime = 0, submissions = 0;
const displayClock = {
  performance: { now: () => displayTime },
  requestAnimationFrame(cb) { animations.set(++id, cb); return id; },
  cancelAnimationFrame(i) { animations.delete(i); },
  setTimeout(cb) { alarms.set(++id, cb); return id; },
  clearTimeout(i) { alarms.delete(i); },
};
function fire(map) {
  assert.equal(map.size,1);
  const [key,cb] = map.entries().next().value;
  map.delete(key);
  cb();
}
const fakeDevice = {
  queue: {
    async onSubmittedWorkDone() { displayTime+=3; },
    submit(commands) { ++submissions; assert.equal(commands.length,1); },
  },
  createTexture({size,usage}) {
    assert(usage & GPUTextureUsage.COPY_SRC);
    const t={width:size[0],height:size[1],destroy(){this.destroyed=true;}};
    textures.push(t);
    return t;
  },
  createCommandEncoder() {
    return {
      copyTextureToTexture(src,dst,size) {
        assert(!src.texture.destroyed);
        assert.deepEqual(size,[src.texture.width,src.texture.height]);
        assert.equal(dst.texture,backbuffer);
        backbuffer.value=src.texture.value;
      },
      finish(){return {};},
    };
  },
};
const backbuffer={};
const canvas = {
  width:90, height:60,
  getContext() {
    acquisitions++;
    return {
      configure(desc) { assert(desc.usage & GPUTextureUsage.COPY_DST); },
      getCurrentTexture() { return backbuffer; },
    };
  },
};
const config={device:fakeDevice,format:"bgra8unorm"};
const offline = createFlintPresentationContext(canvas,{mode:"offscreen"});
offline.configure(config);
const still=offline.getCurrentTexture();
offline.seal(0);
assert.equal(offline.getCurrentTexture(),still);
assert.equal(acquisitions,0);
offline.dispose();
assert(still.destroyed);

const presenter = createFlintPresentationContext(canvas,{clock:displayClock,onPresent:i=>presented.push(i)});
presenter.configure(config);
const issue = i => { presenter.getCurrentTexture().value=i;return presenter.seal(i); };
const older=issue(1),newer=issue(3);
presenter.complete(newer);
presenter.complete(older);
assert.equal(submissions,0);
fire(animations);
assert.deepEqual(presented,[3]);
assert.equal(backbuffer.value,3);
const stale=issue(4);
canvas.width=122;
const resized=issue(5);
presenter.complete(stale);
assert.equal(animations.size,0);
presenter.complete(resized);
fire(animations);
assert.deepEqual(presented,[3,5]);
const producer=createFlintFrameScheduler(fakeDevice.queue,displayClock,null,presenter);
const put=i=>{presenter.getCurrentTexture().value=i;};
await assert.rejects(producer.runFrames(10,put,{maxBatchesInFlight:4}),RangeError);
const bulk=producer.runFrames(105,put,{gpuActiveMs:.01});
await turn();
assert.equal(animations.size,1);
fire(animations);
await bulk;
const report=producer.getSchedulingStats().presentation;
assert(report.peakTextures<=4);
assert.equal(report.presented,1);
assert.equal(report.superseded,104);
assert.equal(report.lastIndex,104);
assert.equal(backbuffer.value,104);
const hidden=producer.runFrames(3,put);
await turn();
fire(alarms);
await hidden;
assert.equal(animations.size,0);
assert.equal(producer.getSchedulingStats().presentation.fallbacks,1);
put(123);
presenter.submitted();
await turn();
await assert.rejects(producer.runFrames(10,put),/Flush pending/);
fire(animations);
await presenter.flush();
assert.equal(backbuffer.value,123);
await assert.rejects(producer.runFrames(5,i=>{put(i);if(i===3)throw Error("failed frame");}),/failed frame/);
assert.equal(animations.size,0);
presenter.dispose();
assert(textures.every(t=>t.destroyed));
assert.throws(()=>presenter.getCurrentTexture(),/disposed/);
console.log("PASS contention recovery, offscreen texture reuse, latest-frame pacing, resize, fallback and disposal");
