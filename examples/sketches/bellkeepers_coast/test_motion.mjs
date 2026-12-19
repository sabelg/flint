// Run against a browser export. Drive the shipped simulation and inspect the
// same named draw transforms used by the renderer, without a graphics device.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const html = readFileSync(process.argv[2] || "build/web/bellkeepers-coast.html", "utf8");
const moduleTag = html.match(/<script[^>]+id="flint-wasm"[^>]*>([^<]+)<\/script>/);
assert.ok(moduleTag, "The requested page must be a Flint browser export");
const names = [];
const draws = new Map();
let memory;
function record(field) {
  return (handle, ...values) => {
    assert.ok(values.every(Number.isFinite), "Non-finite " + field + " on " + names[handle]);
    draws.get(names[handle])[field] = values;
  };
}
const { instance } = await WebAssembly.instantiate(Buffer.from(moduleTag[1], "base64"), {
  env: {
    fminf: Math.min,
    fmaxf: Math.max,
    flint_find_draw(address, length) {
      const name = new TextDecoder().decode(new Uint8Array(memory.buffer, address, length));
      names.push(name);
      draws.set(name, {});
      return names.length - 1;
    },
    flint_set_position: record("position"),
    flint_set_rotation: record("rotation"),
    flint_set_scale: record("scale"),
    flint_set_sun_shadow: () => 1,
  },
});
memory = instance.exports.memory;
const { flint_control: control, flint_frame: frame, flint_read: read } = instance.exports;
let elapsed = 0;
function step() {
  elapsed += 1 / 60;
  frame(1 / 60, elapsed);
}
function until(predicate, message) {
  for (let i = 0; i < 600; i++) {
    step();
    if (predicate()) return;
  }
  assert.fail(message);
}

control(0, 1);
control(2, -1);
until(() => Math.abs(draws.get("Thigh left").rotation[0] - draws.get("Thigh right").rotation[0]) > 15,
  "The walking legs should counter-swing");
until(() => draws.get("Quay fish box").position[1] < 1.8, "A pushed box should fall off the quay");
control(2, 0);
until(() => Math.abs(read(101)) < .12 && Math.abs(draws.get("Quay fish box").position[1] - read(7)) < .08,
  "The fish box should settle at the waterline");
until(() => Math.abs(draws.get("Thigh left").rotation[0]) < .05, "The resting gait should settle");

control(5, 1);
control(1, 1);
until(() => read(10) === 2, "Boarding point should be reachable");
control(3, 1);
assert.equal(read(1), 1);
control(1, 1);
until(() => read(2) + .535 * read(11) > -3.54, "Skiff should steer toward the float");
control(1, 0);
until(() => Math.abs(read(11)) < .09, "Skiff should slow after rowing");
control(2, 1);
function displacement() {
  const [x, , z] = draws.get("Quay float").position;
  return Math.hypot(x + 3.4, z + 1.9);
}
until(() => displacement() > .52, "Hull contact should displace the float");
control(5, 1);
until(() => displacement() < .25, "The tether should pull the float back");
console.log("Passed walking, idle, cargo contact, buoyancy and mooring checks.");
