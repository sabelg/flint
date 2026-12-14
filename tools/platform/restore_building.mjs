// Run with the existing glTF-Transform reference tools installed. Preserve the author's JPEG bitstream.
import { NodeIO } from "@gltf-transform/core";
import { ALL_EXTENSIONS } from "@gltf-transform/extensions";
import { simplify, prune } from "@gltf-transform/functions";
import { MeshoptSimplifier } from "meshoptimizer";
import draco3d from "draco3dgltf";
const [source, output] = process.argv.slice(2);
await MeshoptSimplifier.ready;
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({
    "draco3d.decoder": await draco3d.createDecoderModule(),
  });
const doc = await io.read(source);
for (const ext of doc.getRoot().listExtensionsUsed())
  if (ext.extensionName === "KHR_draco_mesh_compression") ext.dispose();
await doc.transform(
  simplify({ simplifier: MeshoptSimplifier, ratio: 0.12, error: 0.003 }),
  prune(),
);
const scene = doc.getRoot().listScenes()[0],
  parent = doc
    .createNode("Survey Z up to glTF Y up")
    .setRotation([-Math.SQRT1_2, 0, 0, Math.SQRT1_2]);
for (const child of scene.listChildren()) parent.addChild(child);
scene.addChild(parent);
await io.write(output, doc);
