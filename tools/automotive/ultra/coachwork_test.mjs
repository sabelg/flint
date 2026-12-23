// Run with Node 22 and the Studio host's installed three package.
import assert from "node:assert/strict";
import { workshop, taper, occlusion, V } from "./coachwork.js";
const tools = workshop();
const body = tools.part("Shell");
const door = tools.part("Door", [0.7, 0.8, 1], ["y", 1], body);
const pane = tools.part("Window", [0.7, 1, 1], null, door, "Inferred");
const paint = tools.material("Paint", 0x999999, 0.3, 0.7);
tools.box(body, paint, [0, 0.4, 0], [0.9, 0.2, 1], 0.03);
const grid = Array.from({ length: 3 }, (_, i) =>
  Array.from({ length: 3 }, (_, j) => [
    0.7 + 0.01 * (j % 2),
    0.7 + 0.15 * i,
    0.3 + j * 0.35,
  ]),
);
tools.sheet(door, paint, grid);
tools.box(door, paint, [0.7, 0.9, 0.44], [0.02, 0.03, 0.12]);
tools.sheet(
  pane,
  paint,
  grid.map((row) => row.map(([x, y, z]) => [x, y + 0.5, z])),
  false,
);
assert.throws(() => tools.part("Window"), /Duplicate/);
const { root, parts } = tools.finish();
assert.equal(parts.size, 3);
assert.equal(door.children.filter((x) => x.isMesh).length, 1);
assert.equal(pane.userData.source, "Inferred");
assert.equal(pane.children[0].geometry.attributes.position.count, 24);
const tip = () => pane.localToWorld(new V(0, 0, -0.5));
const p = tip();
assert.ok(p.distanceTo(new V(0.7, 1, 0.5)) < 1e-6);
door.rotation.y = 1;
assert.ok(p.distanceTo(tip()) > 0.4);
door.rotation.y = 0;
taper(root, [
  [0.6, 0.5, 0.2],
  [0.6, 0.5, 0.2],
]);
occlusion(root);
root.traverse((o) => {
  if (!o.isMesh) return;
  const { position, normal, color } = o.geometry.attributes;
  assert.equal(position.count, color.count);
  assert.ok(normal.array.every(Number.isFinite));
  assert.ok(position.array.every(Number.isFinite));
});
console.log(
  "Rigid batching, joint-local coordinates, crease and loft surfaces, taper and vertex shading passed",
);
