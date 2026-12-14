// Compare bind-pose covariance against direct transformation of the principal axes.
const assert = require("node:assert/strict");
const { poseRange } = require("../flint_splats.js");
const bind = new Float32Array(32),
  points = new Float32Array(6);
bind.set([1, 2, 3, 0, 1, 0, 0, 4, 0, 9], 16);
const props = bind.slice();
const affine = [0, 2, 0, 0, -1, 0.5, 0, 0, 0, 0, 0.5, 0, 3, 4, 5, 1];
poseRange(bind, props, points, 1, 1, affine);
assert.deepEqual([...points], [0, 0, 0, 1, 7, 6.5]);
assert.deepEqual([...props.slice(20, 26)], [4, -2, 0, 5, 0, 2.25]);
poseRange(
  bind,
  props,
  points,
  1,
  1,
  [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
);
assert.deepEqual([...props], [...bind]);
assert.throws(() => poseRange(bind, props, points, 2, 1, affine));
console.log(
  "Affine Gaussian positions, covariance, component isolation and reversal passed.",
);
