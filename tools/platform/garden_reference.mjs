// Garden proposal for the CC0 Innerscene villa. Run with the existing glTF-Transform tools.
import fs from "node:fs/promises";
import path from "node:path";
import { NodeIO } from "@gltf-transform/core";
import { ALL_EXTENSIONS } from "@gltf-transform/extensions";
import { copyToDocument, unpartition } from "@gltf-transform/functions";
const [house, nursery, turf, destination] = process.argv.slice(2);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS);
const doc = await io.read(house);
const root = doc
  .createNode("Garden proposal")
  .setExtras({ flint_layer: "design" });
doc.getRoot().listScenes()[0].addChild(root);
const physicalGrade = -0.1;
const tex = doc
  .createTexture("Aerial Grass Rock - Poly Haven CC0")
  .setImage(await fs.readFile(turf))
  .setMimeType("image/jpeg");
const lawn = doc
  .createMaterial("Garden lawn")
  .setBaseColorTexture(tex)
  .setRoughnessFactor(0.98);
const pos = [],
  uv = [],
  normals = [],
  triangles = [];
// Keep the pool, house footprint and paved terrace open at the documented slab level.
for (const [x0, z0, x1, z1] of [
  [-16, -28, 34, -15],
  [-16, 0, 34, 18],
  [-16, -15, 0, 0],
  [18, -15, 34, 0],
]) {
  const i = pos.length / 3;
  for (const [x, z] of [
    [x0, z0],
    [x0, z1],
    [x1, z1],
    [x1, z0],
  ]) {
    pos.push(x, physicalGrade, z);
    uv.push(x / 3, z / 3);
    normals.push(0, 1, 0);
  }
  triangles.push(i, i + 1, i + 2, i, i + 2, i + 3);
}
const buffer = doc.getRoot().listBuffers()[0];
function attribute(data, type) {
  return doc.createAccessor().setType(type).setArray(data).setBuffer(buffer);
}
const grass = doc
  .createPrimitive()
  .setMaterial(lawn)
  .setAttribute("POSITION", attribute(Float32Array.from(pos), "VEC3"))
  .setAttribute("NORMAL", attribute(Float32Array.from(normals), "VEC3"))
  .setAttribute("TEXCOORD_0", attribute(Float32Array.from(uv), "VEC2"))
  .setIndices(attribute(Uint16Array.from(triangles), "SCALAR"));
root.addChild(
  doc
    .createNode("Lawn outside building footprint")
    .setMesh(doc.createMesh().addPrimitive(grass)),
);
for (const [plant, locations] of [
  [
    "shrub_02",
    [
      [-1, 1, 1.15],
      [1.4, 1.4, 0.8],
      [4.2, 1.3, 0.9],
      [8.7, 1.2, 0.8],
      [13, 1.1, 1.2],
      [18.7, -4, 0.9],
      [18.8, -9, 0.95],
      [-1, -8, 1.2],
    ],
  ],
  [
    "fir_sapling",
    [
      [-5, 3, 3.5],
      [-5, -11, 4],
      [22, -16, 4.2],
      [11, -20, 3.4],
    ],
  ],
]) {
  const source = await io.read(path.join(nursery, plant, plant + "_1k.gltf"));
  const original = source.getRoot().listMeshes()[0];
  const mesh = copyToDocument(doc, source, [original]).get(original);
  const coords = original
    .listPrimitives()
    .map((p) => p.getAttribute("POSITION"));
  const lo = Math.min(...coords.map((a) => a.getMin([])[1])),
    hi = Math.max(...coords.map((a) => a.getMax([])[1]));
  for (const [i, [x, z, height]] of locations.entries()) {
    const scale = height / (hi - lo),
      yaw = i * 1.9;
    root.addChild(
      doc
        .createNode(plant + " " + (i + 1))
        .setMesh(mesh)
        .setScale([scale, scale, scale])
        .setRotation([0, Math.sin(yaw / 2), 0, Math.cos(yaw / 2)])
        .setTranslation([x, physicalGrade - lo * scale, z]),
    );
  }
}
await doc.transform(unpartition());
await io.write(destination, doc);
