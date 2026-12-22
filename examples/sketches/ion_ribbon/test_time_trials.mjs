// Drive the actual exported Mojo/WASM from the starting grid to both finish lines.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {join} from "node:path";

const dir = process.argv[2] ?? "build/art-gallery";
function loadRace(slug) {
    const page = readFileSync(join(dir, slug + ".html"), "utf8");
    const data = page.match(/<script id="flint-wasm"[^>]*>([^<]*)/)[1];
    const module = new WebAssembly.Module(Buffer.from(data, "base64"));
    const env = {
        fminf: Math.min, fmaxf: Math.max,
        flint_find_draw: () => -1,
        flint_set_position() {}, flint_set_rotation() {}, flint_set_scale() {},
    };
    return new WebAssembly.Instance(module, {env}).exports;
}

for (const slug of ["ion-ribbon", "dust-run"]) {
    const {flint_read: read, flint_frame: frame, flint_control: control} = loadRace(slug);
    frame(0, 0);
    control(0, 1);
    const route = Array.from({length:64}, (_, i) => [read(64+2*i), read(65+2*i)]);
    const clamp = value => Math.max(-1, Math.min(1, value));
    const dt = 1/60;
    for (let n=0; n<9000 && read(0)===1; n++) {
        if (slug === "ion-ribbon") {
            const gate = 1 + Math.floor(read(11)*8/(2*Math.PI) - .54);
            const lane = [-3.5, 3.5, 0][gate%3];
            control(1, clamp((lane-read(12))*.72-read(13)*.19));
            control(3, Number(read(4)>.12));
        } else {
            const x=read(30), z=read(31), yaw=read(32);
            let closest=0, distance=Infinity;
            for (const [i, p] of route.entries()) {
                const d=Math.hypot(x-p[0],z-p[1]);
                if (d<distance) {distance=d; closest=i}
            }
            const target=route[(closest+2)%64];
            const delta=Math.atan2(target[0]-x,target[1]-z)-yaw;
            const turn=Math.atan2(Math.sin(delta),Math.cos(delta));
            control(1,clamp(turn*2.2));
            control(2,Number(read(3)>13 || Math.abs(turn)>.9));
            control(3,Number(Math.abs(turn)>.44));
        }
        frame(dt,(n+1)*dt);
    }
    assert.equal(read(0),2,slug+" finish");
    assert.equal(read(2),1,slug+" progress");
    assert(read(1)>0,slug+" time");
    if (slug==="dust-run") assert.equal(read(5),12,"every flag gate in order");
    else assert(read(5)>=8,"threaded induction gates");
    control(0,1);
    assert.equal(read(1),0,slug+" replay clock");
    assert.equal(read(5),0,slug+" replay gates");
    console.log(slug+" finished and restarted");
}
