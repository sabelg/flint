// Extract only the original terrain seed, block edits, and water in the selected box.
// Reads backup.json from stdin so the 1.3 GB entity backup can stay in the tar archive.
const readline = require("node:readline");
const { once } = require("node:events");
const { unpack } = require("msgpackr");

async function extract() {
  const far = process.argv.includes("--surroundings");
  const bounds = far ? [-160, -224, -152, 160, 288, 168] : [-32, 18, -24, 32, 66, 40];
  const lines = readline.createInterface({ input: process.stdin });
  for await (let line of lines) {
    if (!/^\[\d/.test(line)) continue;
    line = line.replace(/,$|\]$/, ""); // Remove the outer array delimiter or trailing comma.
    const [, encoded] = JSON.parse(line);
    const entity = unpack(Buffer.from(encoded, "base64"));
    const components = new Map();
    for (let i = 1; i < entity.length; i += 2) components.set(entity[i], entity[i + 1]);
    if (!components.has(34)) continue;
    const [[x, y, z]] = components.get(33);
    if ([x, y, z].some((v, axis) => v + 32 <= bounds[axis] || v >= bounds[3+axis])) continue;
    function bytes(id, field) {
      const value = components.get(id)?.[field];
      if (value instanceof Uint8Array) return Buffer.from(value).toString("base64");
      if (value == null || Object.keys(value).length === 0) return "";
      throw Error("Unsupported binary component " + id);
    }
    const record = [x, y, z, bytes(34, 2), bytes(35, 3), bytes(82, 2), bytes(60, 2)];
    if (!process.stdout.write(JSON.stringify(record) + "\n")) await once(process.stdout, "drain");
  }
}
extract().catch(error => { console.error(error.message); process.exitCode = 1; });
