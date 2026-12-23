import { pi } from "./coachwork.js";
import * as T from "three";
import { badge } from "./tacoma.js";
function display(k, g, name, p, w, h, draw) {
  const c = document.createElement("canvas");
  c.width = 1024;
  c.height = 512;
  const ctx = c.getContext("2d");
  draw(ctx);
  const map = new T.CanvasTexture(c);
  map.colorSpace = T.SRGBColorSpace;
  const mat = k.material(name, 0x585858, 0.3, 0.1, {
    map,
    emissive: 0xffffff,
    emissiveMap: map,
    emissiveIntensity: 0.69,
  });
  k.box(g, mat, p, [w, h, 0.002], 0, [0, Math.PI, 0]);
}
function dials(c) {
  c.fillStyle = "#0b1017";
  c.fillRect(0, 0, 1024, 512);
  c.textAlign = "center";
  for (const x of [242, 782]) {
    for (let i = 0; i <= 50; i++) {
      const t = i * 0.093 + 2.386;
      c.beginPath();
      c.strokeStyle = i > 41 ? "#ff4638" : "#9caec3";
      c.lineWidth = i % 5 === 0 ? 6 : 3;
      for (const r of [202, i % 5 === 0 ? 174 : 190])
        c.lineTo(x + r * Math.cos(t), 261 + r * Math.sin(t));
      c.stroke();
      if (i % 5 === 0) {
        c.fillStyle = "#e5faff";
        c.font = "24px sans-serif";
        c.fillText(
          i * (x < 300 ? 0.2 : 3),
          x + 146 * Math.cos(t),
          265 + 146 * Math.sin(t),
        );
      }
    }
    c.beginPath();
    c.strokeStyle = "#f35943";
    c.lineWidth = 7;
    c.moveTo(x, 261);
    c.lineTo(x - 139, 261 + 110);
    c.stroke();
    c.fillStyle = "#f8f8f8";
    c.font = "bold 56px sans-serif";
    c.fillText(x < 300 ? "P" : "0", x, 268);
  }
  c.font = "26px sans-serif";
  c.fillText("4H", 512, 82);
  c.fillText("MPH", 782, 326);
}
function infotainment(c) {
  c.fillStyle = "#1d252e";
  c.fillRect(0, 0, 1024, 512);
  c.fillStyle = "#293845";
  c.fillRect(35, 82, 575, 392);
  c.fillRect(631, 82, 359, 392);
  c.font = "bold 30px sans-serif";
  c.fillStyle = "white";
  c.fillText("Navigation", 61, 142);
  c.fillText("Audio", 659, 142);
  c.font = "26px sans-serif";
  c.fillText("10:24 AM", 854, 52);
  c.fillText("Home", 44, 52);
  c.fillText("No device connected", 664, 301);
  c.save();
  c.beginPath();
  c.rect(35, 167, 575, 308);
  c.clip();
  for (let i = 0; i < 17; i++) {
    c.beginPath();
    c.strokeStyle = "#475969";
    c.lineWidth = 7;
    c.moveTo(35 + i * 59, 128);
    c.lineTo(-160 + i * 59, 507);
    c.stroke();
    c.beginPath();
    c.moveTo(-10, i * 52);
    c.lineTo(650, 230 + i * 52);
    c.stroke();
  }
  c.beginPath();
  c.strokeStyle = "#52c9b8";
  c.lineWidth = 12;
  c.moveTo(155, 530);
  c.lineTo(286, 347);
  c.lineTo(505, 216);
  c.lineTo(865, 312);
  c.stroke();
  c.restore();
}
export function cabin(k) {
  const {
    part,
    box,
    pipe,
    cyl,
    ring,
    trim,
    black,
    steel,
    alloy,
    dark,
    material,
    decal,
  } = k;
  const leather = material("Black upholstery", 0x25272b, 0.49, 0.02, {
    sheen: 0.23,
    sheenColor: new T.Color(0x908c86),
  });
  const fabric = material("Woven insert", 0x373a3d, 0.83, 0, {
    sheen: 0.31,
    sheenColor: new T.Color(0x85898d),
  });
  const stitch = material("Stitch", 0x78787c, 0.81),
    carpet = material("Floor carpet", 0x13151b, 0.96),
    roof = material("Roof lining", 0x676968, 0.88);
  const floor = part("Floor"),
    lining = part("Headliner"),
    dash = part("Dashboard"),
    wheel = k.refined
      ? part("Steering wheel", [0.414, 1.14, 0.558], ["z", 1.91])
      : part("Steering wheel"),
    center = part("Center console"),
    cluster = part("Instrument cluster"),
    screen = part("Infotainment");
  box(floor, carpet, [0, 0.645, 0.047], [1.687, 0.074, 2.05]);
  box(lining, roof, [0, 1.796, -0.182], [1.442, 0.039, 1.455], 0.016);
  box(lining, trim, [0, 1.764, 0.329], [0.258, 0.057, 0.256]);
  pipe(
    lining,
    black,
    [
      [0, 1.78, 0.507],
      [0, 1.621, 0.627],
    ],
    0.019,
  );
  box(lining, black, [0, 1.631, 0.612], [0.314, 0.094, 0.051], 0.026);
  box(lining, steel, [0, 1.631, 0.584], [0.297, 0.077, 0.011]);
  for (const z of [-0.56, 0.121])
    for (const s of [-1, 1]) {
      const f = z > 0,
        x = s * 0.415;
      const seat = part(
        (f ? "Front " : "Rear ") + (s > 0 ? "left" : "right") + " seat",
      );
      if (k.refined) {
        const sgn = Math.sign(x);
        const sections = [
          [-0.264, 0.053],
          [-0.234, 0.092],
          [-0.204, 0.113],
          [-0.168, 0.074],
          [-0.144, 0.041],
          [0, 0.032],
          [0.144, 0.041],
          [0.168, 0.074],
          [0.204, 0.113],
          [0.234, 0.092],
          [0.264, 0.053],
        ];
        k.sheet(
          seat,
          leather,
          [
            [0.931, 0.01, 1],
            [1.052, 0.03, 1],
            [1.178, 0.021, 1.01],
            [1.298, 0.005, 0.988],
            [1.375, -0.027, 0.924],
            [1.444, -0.057, 0.75],
          ].map(([y, d, w]) =>
            sections.map(([a, r]) => [x + w * a, y, z - 0.047 + d + r]),
          ),
        );
        for (const side of [-1, 1]) {
          pipe(
            seat,
            stitch,
            [
              [x + side * 0.188, 0.939, z + 0.04],
              [x + side * 0.188, 1.09, z + 0.077],
              [x + side * 0.19, 1.27, z + 0.053],
              [x + side * 0.139, 1.414, z - 0.002],
            ],
            0.002,
            true,
          );
        }
        box(
          seat,
          black,
          [x - sgn * 0.265, 0.981, z + 0.079],
          [0.05, 0.103, 0.066],
          0.019,
        );
        box(
          seat,
          k.red,
          [x - sgn * 0.265, 1.033, z + 0.079],
          [0.034, 0.013, 0.049],
        );
        pipe(
          seat,
          trim,
          [
            [x + sgn * 0.307, 0.74, z + 0.121],
            [x + sgn * 0.314, 1.41, z - 0.115],
            [x + sgn * 0.317, 1.58, z - 0.143],
          ],
          0.018,
        );
        box(
          seat,
          trim,
          [x + sgn * 0.31, 1.577, z - 0.151],
          [0.054, 0.091, 0.073],
        );
        box(
          seat,
          leather,
          [x, 1.096, z - 0.208],
          [0.411, 0.203, 0.038],
          0.018,
          [-0.148, 0, 0],
        );
        pipe(
          seat,
          stitch,
          [
            [x - 0.18, 1.187, z - 0.242],
            [x, 1.189, z - 0.245],
            [x + 0.18, 1.187, z - 0.242],
          ],
          0.002,
        );
      }
      box(seat, trim, [x, 0.752, z + 0.131], [0.51, 0.168, 0.384], 0.051);
      box(seat, leather, [x, 0.859, z + 0.164], [0.573, 0.144, 0.492], 0.065);
      if (k.refined) {
        const stations = [
          [-0.042, 0.925],
          [-0.013, 0.948],
          [0.076, 0.944],
          [0.181, 0.94],
          [0.315, 0.957],
          [0.358, 0.949],
          [0.376, 0.914],
        ];
        k.sheet(
          seat,
          fabric,
          stations.map(([a, b]) =>
            [-1, -0.84, -0.45, 0, 0.45, 0.84, 1].map((t) => [
              x + 0.179 * t,
              b + 0.011 * t * t,
              z + a,
            ]),
          ),
        );
        for (const s of [-1, 1]) {
          pipe(
            seat,
            stitch,
            stations.map(([a, b]) => [x + 0.155 * s, b + 0.009, z + a]),
            0.0017,
            true,
          );
        }
      } else
        box(seat, fabric, [x, 0.927, z + 0.159], [0.354, 0.034, 0.423], 0.016);
      box(
        seat,
        leather,
        [x, 1.152, z - 0.133],
        [0.539, 0.593, 0.147],
        0.064,
        [-0.15, 0, 0],
      );
      box(
        seat,
        fabric,
        [x, 1.174, z - 0.061],
        [0.334, 0.476, 0.057],
        0.026,
        [-0.15, 0, 0],
      );
      for (const a of [-1, 1]) {
        box(
          seat,
          leather,
          [x + a * 0.207, 1.129, z - 0.063],
          [0.125, 0.52, 0.151],
          0.058,
          [-0.18, 0, 0],
        );
        box(
          seat,
          leather,
          [x + a * 0.222, 0.927, z + 0.19],
          [0.098, 0.085, 0.422],
          0.041,
        );
        pipe(
          seat,
          stitch,
          [
            [x + a * 0.157, 0.957, z + 0.4],
            [x + a * 0.157, 0.957, z + 0.019],
            [x + a * 0.157, 1.35, z - 0.047],
          ],
          0.002,
        );
        cyl(seat, alloy, [x + a * 0.078, 1.445, z - 0.178], 0.012, 0.153);
      }
      box(seat, leather, [x, 1.552, z - 0.175], [0.291, 0.214, 0.169], 0.074);
      if (!k.refined)
        for (let i = 0; i < 5; i++)
          box(
            seat,
            trim,
            [x, 0.95, z + 0.062 + i * 0.069],
            [0.331, 0.002, 0.004],
            0,
          );
      box(seat, black, [s * 0.67, 1.192, z - 0.17], [0.04, 0.651, 0.025]);
    }
  for (const [y, z, w, h, d] of [
    [0.876, -0.446, 0.356, 0.147, 0.512],
    [1.151, -0.719, 0.354, 0.596, 0.191],
    [1.48, -0.755, 0.227, 0.146, 0.132],
  ])
    box(
      part(
        y < 1
          ? "Rear center cushion"
          : y < 1.4
            ? "Rear center seat"
            : "Rear center rest",
      ),
      leather,
      [0, y, z],
      [w, h, d],
      0.046,
    );
  if (k.refined) {
    for (const s of [-1, 1]) {
      box(lining, roof, [s * 0.393, 1.758, 0.346], [0.45, 0.034, 0.211], 0.018);
      box(
        lining,
        trim,
        [s * 0.393, 1.738, 0.346],
        [0.261, 0.014, 0.131],
        0.008,
      );
      pipe(
        lining,
        roof,
        [
          [s * 0.754, 1.739, -0.01],
          [s * 0.678, 1.67, 0.011],
          [s * 0.666, 1.667, 0.26],
          [s * 0.735, 1.733, 0.282],
        ],
        0.019,
        true,
      );
      box(floor, carpet, [s * 0.445, 0.691, 0.612], [0.52, 0.023, 0.494]);
      for (let i = 0; i < 11; i++)
        box(
          floor,
          dark,
          [s * 0.445 + (i - 5) * 0.033, 0.704, 0.612],
          [0.014, 0.006, 0.363],
          0.002,
        );
    }
    for (const x of [0.312, 0.477]) {
      const w = x < 0.4 ? 0.052 : 0.118;
      pipe(
        floor,
        steel,
        [
          [x, 0.764, 0.821],
          [x, 0.92, 0.964],
        ],
        0.013,
      );
      box(
        floor,
        trim,
        [x, 0.768, 0.793],
        [w, 0.107, 0.022],
        0.009,
        [0.249, 0, 0],
      );
      for (let i = 0; i < 6; i++)
        box(
          floor,
          dark,
          [x, 0.733 + 0.014 * i, 0.77 + i * 0.003],
          [w - 0.01, 0.006, 0.008],
        );
    }
    k.sheet(
      dash,
      leather,
      [
        [0.686, 1.287],
        [0.699, 1.318],
        [0.768, 1.361],
        [0.921, 1.336],
        [1.075, 1.306],
      ].map(([z, y]) =>
        [
          [-0.823, -0.031],
          [-0.61, -0.021],
          [-0.22, -0.021],
          [0, -0.029],
          [0.186, -0.018],
          [0.261, 0.041],
          [0.432, 0.072],
          [0.556, 0.052],
          [0.673, -0.017],
          [0.819, -0.037],
        ].map(([x, h]) => [x, y + h, z + 0.061 * Math.abs(x) + 0.074]),
      ),
    );
    for (const y of [1.247, 1.254])
      pipe(
        dash,
        stitch,
        [
          [-0.764, y, 0.78],
          [-0.539, y, 0.782],
          [-0.215, y, 0.781],
        ],
        0.0015,
        true,
      );
    ring(dash, k.red, [0.221, 1.195, 0.723], 0.033, 0.004);
    cyl(dash, black, [0.221, 1.195, 0.722], 0.03, 0.021, "z");
    decal(
      dash,
      "START",
      [0.221, 1.195, 0.708],
      0.048,
      0.013,
      [0, pi, 0],
      "#eceef0",
    );
    for (const x of [-0.127, 0.127]) {
      ring(center, alloy, [x, 1.102, 0.605], 0.036, 0.003);
      for (let i = 0; i < 40; i++) {
        const angle = (i * pi) / 20;
        box(
          center,
          steel,
          [x + 0.041 * Math.cos(angle), 1.102 + 0.041 * Math.sin(angle), 0.621],
          [0.002, 0.002, 0.021],
          0,
        );
      }
    }
    for (const x of [-0.064, 0, 0.064])
      decal(
        center,
        x ? "AUTO" : "A/C",
        [x, 1.077, 0.65],
        0.046,
        0.015,
        [0, pi, 0],
        "#ccd1d7",
      );
    for (let j = 0; j < 5; j++)
      decal(
        center,
        ["P", "R", "N", "D", "S"][j],
        [-0.101, 0.96, 0.567 - j * 0.033],
        0.016,
        0.016,
        [-pi / 2, 0, pi],
        "#dadde1",
      );
  }
  box(dash, trim, [0, 1.085, 0.973], [1.639, 0.356, 0.394], 0.068);
  box(dash, leather, [0, 1.271, 0.994], [1.658, 0.099, 0.414], 0.041);
  box(dash, steel, [0, 1.189, 0.786], [1.623, 0.033, 0.038]);
  box(dash, trim, [-0.456, 1.056, 0.768], [0.534, 0.208, 0.099], 0.039);
  box(dash, black, [-0.453, 1.081, 0.712], [0.172, 0.058, 0.021]);
  decal(
    dash,
    "T A C O M A",
    [-0.431, 1.231, 0.779],
    0.34,
    0.045,
    [0, pi, 0],
    "#adb4b7",
  );
  for (const x of [-0.722, 0, 0.722]) {
    const w = x ? 0.147 : 0.337;
    box(dash, steel, [x, 1.196, 0.741], [w + 0.031, 0.116, 0.094], 0.017);
    box(dash, dark, [x, 1.196, 0.711], [w, 0.094, 0.061]);
    for (let i = -2; i <= 2; i++)
      box(dash, trim, [x, 1.196 + i * 0.016, 0.678], [w - 0.01, 0.006, 0.016]);
    for (const side of [-1, 1])
      box(
        dash,
        black,
        [x + side * w * 0.32, 1.196, 0.674],
        [0.006, 0.093, 0.013],
      );
    box(dash, alloy, [x, 1.196, 0.669], [0.039, 0.014, 0.018]);
  }
  box(cluster, black, [0.414, 1.299, 0.792], [0.409, 0.21, 0.215], 0.037);
  display(
    k,
    cluster,
    "Instrument graphics",
    [0.414, 1.294, 0.682],
    0.361,
    0.165,
    dials,
  );
  box(screen, black, [0, 1.374, 0.767], [0.394, 0.224, 0.061], 0.017);
  display(
    k,
    screen,
    "Media display",
    [0, 1.375, 0.734],
    0.365,
    0.193,
    infotainment,
  );
  box(center, black, [0, 1.077, 0.729], [0.363, 0.144, 0.151], 0.019);
  for (const x of [-0.127, 0, 0.127]) {
    const y = x ? 1.102 : 1.2;
    if (k.refined && !x) {
      cyl(center, black, [0, 1.198, 0.666], 0.018, 0.022, "z");
      ring(center, steel, [0, 1.198, 0.653], 0.018, 0.002);
      continue;
    }
    cyl(center, alloy, [x, y, 0.646], x ? 0.042 : 0.026, 0.048, "z");
    cyl(center, trim, [x, y, 0.633], x ? 0.038 : 0.022, 0.052, "z");
    if (x)
      decal(center, "70°", [x, y, 0.605], 0.057, 0.025, [0, pi, 0], "#f1faff");
  }
  for (let i = -3; i <= 3; i++) {
    box(center, steel, [i * 0.034, 1.045, 0.643], [0.026, 0.018, 0.032]);
    box(center, black, [i * 0.034, 1.126, 0.648], [0.031, 0.039, 0.03]);
    box(
      center,
      i === 0 ? k.red : stitch,
      [i * 0.034, 1.131, 0.631],
      [0.014, 0.005, 0.003],
    );
  }
  box(center, trim, [0, 0.804, 0.356], [0.34, 0.269, 0.99], 0.037);
  box(center, leather, [0, 0.987, 0.022], [0.368, 0.142, 0.348], 0.055);
  box(center, black, [0, 0.939, 0.422], [0.283, 0.033, 0.43]);
  for (const s of [-1, 1]) {
    box(center, steel, [s * 0.156, 0.931, 0.433], [0.03, 0.066, 0.45]);
    cyl(center, dark, [s * 0.066, 0.967, 0.288], 0.047, 0.027);
    ring(center, steel, [s * 0.066, 0.979, 0.288], 0.049, 0.005, "y");
  }
  if (k.refined) {
    // Four gathered folds converge on the selector. End the gaiter at
    // the plinth so it does not float off the tunnel at low angles.
    const folds = [
      [0.957, 0.075, 0.11],
      [0.967, 0.068, 0.095],
      [0.991, 0.051, 0.065],
      [1.014, 0.036, 0.048],
      [1.042, 0.028, 0.034],
      [1.067, 0.027, 0.032],
    ];
    k.sheet(
      center,
      leather,
      folds.map(([h, w, d], i) =>
        Array.from({ length: 33 }, (_, j) => {
          const t = (pi * j) / 16;
          const fold = 1 + 0.122 * Math.cos(5 * t + i * 0.93);
          const corner = (a) => Math.sign(a) * Math.sqrt(Math.abs(a)) * fold;
          return [w * corner(Math.cos(t)), h, 0.496 + d * corner(Math.sin(t))];
        }),
      ),
    );
    for (const side of [-1, 1]) {
      pipe(
        center,
        stitch,
        folds.map(([h, w, d]) => [side * w * 0.37, h + 0.001, 0.496 - d]),
        0.0015,
        true,
      );
      pipe(
        center,
        trim,
        [
          [side * 0.155, 0.944, 0.286],
          [side * 0.165, 0.977, 0.514],
          [side * 0.17, 1.034, 0.625],
          [side * 0.177, 1.115, 0.675],
        ],
        0.019,
        true,
      );
      pipe(
        dash,
        steel,
        [
          [side * 0.181, 1.027, 0.665],
          [side * 0.203, 1.105, 0.674],
          [side * 0.202, 1.226, 0.681],
          [side * 0.169, 1.26, 0.693],
          [side * 0.032, 1.26, 0.693],
        ],
        0.009,
        true,
      );
      for (let j = 0; j < 3; j++) {
        const p = side * 0.111;
        box(
          center,
          black,
          [p, 0.963, 0.462 + j * 0.041],
          [0.046, 0.014, 0.035],
          0.004,
        );
        box(
          center,
          stitch,
          [p, 0.971, 0.462 + j * 0.041],
          [0.012, 0.002, 0.004],
          0,
        );
      }
    }
    for (let j = 0; j < 4; j++) {
      decal(
        center,
        "PRND"[j],
        [0.085, 0.975, 0.573 - j * 0.035],
        0.023,
        0.016,
        [-pi / 2, 0, pi],
        j ? "#eeeeee" : "#52a3ff",
      );
    }
    box(center, trim, [0, 1.103, 0.489], [0.087, 0.084, 0.097], 0.022);
    box(center, black, [0, 1.124, 0.488], [0.093, 0.045, 0.111], 0.015);
    box(center, leather, [0, 1.149, 0.49], [0.098, 0.043, 0.116], 0.02);
    box(center, k.red, [0, 1.126, 0.431], [0.052, 0.004, 0.003], 0.001);
    for (let i = 0; i < 38; i++) {
      const t = (2 * pi * i) / 38;
      box(
        center,
        trim,
        [0.098 + 0.036 * Math.sin(t), 0.985, 0.384 + 0.036 * Math.cos(t)],
        [0.003, 0.019, 0.003],
        0,
        [0, t, 0],
      );
    }
    for (let i = 0; i < 34; i++) {
      for (const side of [-1, 1])
        box(
          dash,
          stitch,
          [side * (0.203 + 0.015 * i), 1.282, 0.685],
          [0.009, 0.0018, 0.002],
          0,
        );
    }
  } else {
    box(center, leather, [0, 0.987, 0.496], [0.135, 0.084, 0.177], 0.031);
    cyl(center, steel, [0, 1.046, 0.496], 0.026, 0.129);
    box(center, leather, [0, 1.115, 0.489], [0.084, 0.071, 0.098], 0.026);
    box(center, alloy, [0, 1.14, 0.476], [0.074, 0.022, 0.078]);
  }
  cyl(center, black, [0.098, 0.98, 0.384], 0.036, 0.041);
  ring(center, alloy, [0.098, 0.996, 0.384], 0.035, 0.003, "y");
  const x = 0.414,
    y = 1.14,
    z = 0.558;
  cyl(wheel, trim, [x, y, z + 0.127], 0.057, 0.127, "z");
  ring(wheel, leather, [x, y, z], 0.189, 0.023);
  ring(wheel, stitch, [x, y, z - 0.014], 0.173, 0.0017);
  box(wheel, steel, [x, y, z], [0.375, 0.082, 0.038], 0.016);
  for (const s of [-1, 1]) {
    pipe(
      wheel,
      steel,
      [
        [x + s * 0.061, y - 0.039, z],
        [x + s * 0.076, y - 0.17, z],
      ],
      0.019,
    );
    box(
      wheel,
      trim,
      [x + s * 0.126, y, z - 0.015],
      [0.101, 0.071, 0.035],
      0.015,
    );
    for (let i = -1; i <= 1; i++)
      for (const dy of [-0.012, 0.012]) {
        box(
          wheel,
          black,
          [x + s * 0.126 + i * 0.025, y + dy, z - 0.033],
          [0.022, 0.018, 0.009],
        );
        box(
          wheel,
          stitch,
          [x + s * 0.126 + i * 0.025, y + dy, z - 0.038],
          [0.009, 0.003, 0.002],
        );
      }
  }
  if (k.refined) {
    for (const side of [-1, 1]) {
      const px = x + side * 0.129;
      cyl(wheel, steel, [px, y, z - 0.039], 0.019, 0.007, "z", 32);
      cyl(wheel, trim, [px, y, z - 0.043], 0.016, 0.006, "z", 32);
      decal(
        wheel,
        side === 1 ? "OK" : "+",
        [px, y, z - 0.047],
        0.038,
        0.012,
        [0, pi, 0],
        "#e9f1ff",
      );
      pipe(
        wheel,
        black,
        [
          [x + side * 0.074, y - 0.048, z - 0.006],
          [x + side * 0.048, y - 0.097, z],
          [x + side * 0.062, y - 0.158, z],
        ],
        0.018,
        true,
      );
      pipe(
        dash,
        trim,
        [
          [x + side * 0.02, y + 0.025, z + 0.091],
          [x + side * 0.144, y + 0.044, z + 0.084],
          [x + side * 0.222, y + 0.058, z + 0.065],
        ],
        0.013,
        true,
      );
      cyl(
        dash,
        black,
        [x + side * 0.212, y + 0.058, z + 0.065],
        0.02,
        0.06,
        "x",
      );
      for (let i = -1; i <= 1; i++)
        ring(
          dash,
          steel,
          [x + side * 0.212 + i * 0.01, y + 0.058, z + 0.065],
          0.02,
          0.001,
          "x",
        );
    }
    for (let i = 0; i < 35; i++) {
      const a = (i * 2 * pi) / 35;
      box(
        wheel,
        stitch,
        [x + 0.076 * Math.sin(a), y + 0.064 * Math.cos(a), z - 0.051],
        [0.006, 0.0016, 0.0016],
        0,
        [0, 0, -a],
      );
    }
  }
  box(wheel, leather, [x, y, z - 0.015], [0.166, 0.145, 0.078], 0.032);
  if (k.refined) {
    for (const s of [-1, 1]) {
      pipe(
        wheel,
        alloy,
        [
          [x + s * 0.055, y - 0.157, z - 0.018],
          [x + s * 0.084, y - 0.058, z - 0.023],
          [x + s * 0.149, y - 0.044, z - 0.024],
          [x + s * 0.173, y - 0.019, z - 0.02],
          [x + s * 0.142, y + 0.044, z - 0.022],
          [x + s * 0.068, y + 0.048, z - 0.028],
        ],
        0.005,
        true,
      );
      for (let j = 0; j < 20; j++) {
        const a = j * 0.054 - 0.48;
        box(
          wheel,
          stitch,
          [x + s * 0.183 * Math.cos(a), y + 0.183 * Math.sin(a), z - 0.021],
          [0.006, 0.0015, 0.0015],
          0,
          [0, 0, s * a],
        );
      }
    }
    decal(
      wheel,
      "SRS AIRBAG",
      [x, y - 0.038, z - 0.056],
      0.069,
      0.011,
      [0, pi, 0],
      "#71767c",
    );
  }
  badge(k, wheel, [x, y + 0.012, z - 0.058], 0.324);
}
export function powertrain(k) {
  const {
    part,
    cyl,
    box,
    pipe,
    ring,
    trim,
    alloy,
    black,
    dark,
    steel,
    silver,
    front,
    rear,
  } = k;
  const inferred = (n) => part(n, undefined, null, undefined, "Inferred");
  const frame = inferred("Ladder frame"),
    susp = inferred("Suspension"),
    trans = inferred("Transmission"),
    drive = inferred("Driveshafts"),
    exhaust = inferred("Exhaust"),
    diff = inferred("Differentials");
  const lining = part("Wheel wells");
  for (const s of [-1, 1]) {
    box(frame, trim, [s * 0.499, 0.431, 0.016], [0.137, 0.174, 4.92], 0.032);
    for (const z of [front, rear]) {
      box(lining, dark, [s * 0.585, 0.768, z], [0.082, 0.595, 1.009], 0.082);
      for (const dz of [-0.224, 0.224]) {
        pipe(
          susp,
          black,
          [
            [s * 0.485, 0.382, z + dz],
            [s * 0.8, 0.332, z],
            [s * 0.491, 0.678, z + dz],
          ],
          0.033,
        );
      }
      cyl(susp, alloy, [s * 0.678, 0.61, z], 0.044, 0.41);
      const coil = Array.from({ length: 78 }, (_, i) => [
        s * 0.679 + 0.077 * Math.cos(i * 0.524),
        0.437 + i * 0.0049,
        z + 0.077 * Math.sin(i * 0.524),
      ]);
      pipe(susp, steel, coil, 0.012);
      cyl(susp, black, [s * 0.677, 0.843, z], 0.123, 0.04);
    }
  }
  for (const z of [-2.42, -1.07, -0.18, 0.813, 1.62, 2.298])
    box(frame, trim, [0, 0.467, z], [1.06, 0.108, 0.127]);
  for (const z of [front, rear]) {
    const axle = inferred(z === front ? "Front half shafts" : "Rear axle");
    cyl(axle, black, [0, 0.405, z], 0.064, 1.673, "x");
    cyl(diff, trim, [0, 0.406, z], 0.159, 0.223, "z", 16, 0.13);
    cyl(diff, steel, [0, 0.406, z - 0.124], 0.121, 0.026, "z", 12);
    for (const s of [-1, 1])
      cyl(axle, trim, [s * 0.756, 0.405, z], 0.117, 0.13, "x");
  }
  for (const s of [-1, 1])
    pipe(
      susp,
      steel,
      [
        [s * 0.48, 0.395, -0.742],
        [s * 0.628, 0.368, rear],
      ],
      0.031,
    );
  cyl(trans, steel, [0, 0.511, 0.797], 0.167, 1.226, "z", 14, 0.106);
  for (let i = 0; i < 8; i++)
    cyl(
      trans,
      alloy,
      [0, 0.515, 0.646 + i * 0.092],
      0.148 + i * 0.006,
      0.018,
      "z",
    );
  box(trans, steel, [0.079, 0.484, 0.11], [0.458, 0.301, 0.348], 0.079);
  pipe(
    drive,
    steel,
    [
      [0, 0.437, 0.102],
      [0, 0.407, rear],
    ],
    0.054,
  );
  pipe(
    drive,
    steel,
    [
      [0.235, 0.463, 0.182],
      [0.209, 0.414, 1.46],
      [0.018, 0.418, front],
    ],
    0.038,
  );
  box(frame, black, [0.326, 0.487, -0.596], [0.283, 0.291, 1.127], 0.083);
  box(frame, steel, [0, 0.337, 1.85], [0.931, 0.094, 1.051], 0.042);
  for (let i = -3; i <= 3; i++)
    box(frame, trim, [i * 0.111, 0.281, 1.94], [0.039, 0.012, 0.413]);
  pipe(
    exhaust,
    steel,
    [
      [-0.286, 0.687, 1.89],
      [-0.326, 0.423, 1.026],
      [-0.327, 0.387, -1.13],
      [-0.312, 0.596, -1.56],
      [-0.319, 0.485, -2.103],
      [-0.856, 0.351, -2.268],
    ],
    0.042,
    true,
  );
  cyl(exhaust, alloy, [-0.323, 0.413, -0.614], 0.106, 0.673, "z");
  cyl(exhaust, black, [-0.837, 0.353, -2.27], 0.063, 0.203, "x");
  ring(frame, dark, [0, 0.514, -2.063], 0.268, 0.103, "y");
  cyl(frame, steel, [0, 0.578, -2.063], 0.202, 0.112);
  bay(k, inferred);
  if (k.refined) serviceDetails(k, inferred);
}
function bay(k, inferred) {
  const { box, pipe, cyl, trim, dark, black, steel, silver, alloy, material } =
    k;
  const core = inferred("T24A-FTS layout"),
    air = inferred("Air intake"),
    battery = inferred("Battery"),
    cool = inferred("Cooling and reservoirs"),
    wires = inferred("Hoses and wiring");
  const resin = material("Translucent tank", 0xdedbd0, 0.34),
    cap = material("Service caps", 0xffb124, 0.46),
    blue = material("Washer", 0x2d71cb, 0.42);
  box(core, dark, [0, 0.799, 1.793], [1.598, 0.169, 1.238]);
  box(core, steel, [0, 0.891, 1.766], [0.531, 0.472, 0.733], 0.072);
  box(core, trim, [0, 1.14, 1.751], [0.465, 0.133, 0.632], 0.051);
  for (let i = 0; i < 4; i++) {
    box(core, black, [0, 1.215, 1.526 + i * 0.124], [0.383, 0.056, 0.077]);
    pipe(
      core,
      steel,
      [
        [-0.106, 1.201, 1.514 + i * 0.114],
        [-0.228, 1.209, 1.512 + i * 0.114],
        [-0.285, 1.053, 1.512 + i * 0.114],
      ],
      0.033,
      true,
    );
  }
  cyl(core, alloy, [-0.336, 1.044, 1.797], 0.118, 0.192, "z");
  cyl(core, cap, [0.137, 1.246, 1.994], 0.036, 0.031);
  for (const s of [-1, 1]) {
    box(core, silver, [s * 0.678, 1.04, 1.787], [0.23, 0.235, 1.227], 0.05);
    box(core, silver, [s * 0.758, 1.191, 1.804], [0.089, 0.062, 1.208]);
    for (let i = 0; i < 6; i++)
      cyl(
        core,
        steel,
        [s * 0.751, 1.229, 1.287 + i * 0.185],
        0.014,
        0.015,
        "y",
        6,
      );
    for (let i = 0; i < 5; i++)
      pipe(
        wires,
        i % 3 ? dark : trim,
        [
          [s * (0.71 - i * 0.052), 1.191, 1.231],
          [s * (0.411 - i * 0.039), 1.235, 1.393 + i * 0.023],
          [s * (0.326 - i * 0.026), 1.143, 1.674 + i * 0.098],
          [s * 0.329, 1.176, 2.196],
          [s * 0.591, 1.146, 2.278 + i * 0.011],
        ],
        0.009 + i * 0.002,
        true,
      );
  }
  box(battery, black, [-0.497, 1.121, 1.463], [0.321, 0.205, 0.245]);
  box(battery, resin, [-0.497, 1.192, 1.463], [0.298, 0.062, 0.234]);
  box(battery, dark, [-0.497, 1.227, 1.463], [0.331, 0.032, 0.253]);
  box(battery, k.red, [-0.418, 1.253, 1.54], [0.068, 0.046, 0.065]);
  box(air, trim, [-0.527, 1.102, 2.017], [0.338, 0.233, 0.415], 0.028);
  box(air, black, [-0.527, 1.182, 2.017], [0.353, 0.018, 0.437]);
  pipe(
    air,
    trim,
    [
      [-0.514, 1.143, 2.242],
      [-0.395, 1.18, 1.968],
      [-0.241, 1.156, 2.051],
      [0.034, 1.074, 2.129],
    ],
    0.071,
    true,
  );
  for (let i = 0; i < 8; i++)
    cyl(
      air,
      dark,
      [-0.256 + i * 0.021, 1.16 - i * 0.007, 2.035 + i * 0.009],
      0.078,
      0.01,
      "x",
    );
  for (const [x, z] of [
    [0.514, 1.453],
    [0.604, 2.122],
    [0.085, 2.222],
  ]) {
    box(
      cool,
      resin,
      [x, 1.134, z],
      [x === 0.085 ? 0.412 : 0.156, 0.135, 0.143],
      0.041,
    );
    cyl(cool, x === 0.604 ? blue : black, [x, 1.217, z], 0.042, 0.034);
  }
  box(core, black, [0.508, 1.123, 1.795], [0.264, 0.216, 0.329], 0.037);
  box(cool, trim, [0, 1.044, 2.386], [1.495, 0.303, 0.163]);
  for (let i = -6; i <= 6; i++)
    cyl(cool, steel, [i * 0.102, 1.204, 2.393], 0.013, 0.012, "y", 6);
}

// Schematic packaging. No fitment, service routing or wear is inferred from VIN.
function serviceDetails(k, inferred) {
  const {
    part,
    box,
    pipe,
    cyl,
    ring,
    dark,
    black,
    silver,
    steel,
    alloy,
    trim,
    front,
    rear,
  } = k;
  const loom = inferred("Engine connectors"),
    shield = inferred("Heat shielding"),
    joints = inferred("Driveline joints");
  const jacket = k.material("Cable jacket", 0x30333a, 0.54, 0.06);
  const ceramic = k.material("Connector resin", 0xaaa897, 0.41, 0.08);
  // Corrugated harnesses use the same centreline for insulation and clips.
  function route(g, points, r, count) {
    const curve = new T.CatmullRomCurve3(
      points.map((p) => new T.Vector3(...p)),
    );
    pipe(g, jacket, points, r, true);
    for (let i = 0; i < count; i++) {
      const t = (i + 0.5) / count,
        band = i % 17 === 8;
      const geo = new T.CylinderGeometry(
        r * 1.13,
        r * 1.13,
        band ? 0.015 : 0.003,
        12,
        1,
        true,
      );
      geo.applyQuaternion(
        new T.Quaternion().setFromUnitVectors(
          new T.Vector3(0, 1, 0),
          curve.getTangentAt(t),
        ),
      );
      k.add(g, band ? steel : black, geo, curve.getPointAt(t).toArray());
    }
  }
  route(
    loom,
    [
      [-0.592, 1.202, 1.287],
      [-0.355, 1.257, 1.328],
      [-0.111, 1.269, 1.364],
      [0.21, 1.266, 1.398],
      [0.373, 1.208, 1.583],
      [0.491, 1.192, 1.667],
    ],
    0.021,
    117,
  );
  route(
    loom,
    [
      [-0.433, 1.204, 1.785],
      [-0.351, 1.238, 1.971],
      [-0.22, 1.267, 2.029],
      [-0.031, 1.231, 2.06],
      [0.053, 1.18, 2.168],
    ],
    0.018,
    80,
  );
  for (let i = 0; i < 4; i++) {
    const z = 1.51 + 0.121 * i;
    box(loom, steel, [0, 1.235, z], [0.125, 0.023, 0.073], 0.011);
    cyl(loom, trim, [0, 1.256, z], 0.029, 0.026, "y", 24);
    box(loom, ceramic, [0.041, 1.261, z], [0.045, 0.024, 0.031], 0.005);
    for (let j = -1; j <= 1; j++)
      pipe(
        loom,
        j === 0 ? steel : jacket,
        [
          [0.061, 1.262, z + 0.006 * j],
          [0.085, 1.279, z + 0.013 * j],
          [0.143, 1.259, z + 0.022 * j],
        ],
        0.003,
        true,
      );
    pipe(
      loom,
      alloy,
      [
        [-0.079, 1.231, z],
        [-0.116, 1.27, z],
        [-0.197, 1.274, z + 0.02],
        [-0.255, 1.181, z + 0.04],
      ],
      0.007,
      true,
    );
    bolt(loom, -0.079, 1.247, z);
  }
  for (const s of [-1, 1]) {
    const x = 0.658 * s;
    cyl(loom, silver, [x, 1.163, 1.72], 0.095, 0.049);
    cyl(loom, black, [x, 1.193, 1.72], 0.053, 0.021);
    for (let i = 0; i < 3; i++)
      bolt(
        loom,
        x + 0.073 * Math.sin((i * 2 * pi) / 3),
        1.194,
        1.72 + 0.073 * Math.cos((i * 2 * pi) / 3),
      );
    for (let i = 0; i < 7; i++)
      cyl(
        joints,
        trim,
        [s * (0.565 + i * 0.016), 0.405, front],
        0.082 - i * 0.003,
        0.011,
        "x",
        20,
      );
    for (const z of [front, rear]) {
      for (let j = 0; j < 5; j++) {
        const a = pi * (0.1 + j * 0.2);
        cyl(
          joints,
          alloy,
          [s * 0.103 * Math.sin(a), 0.406 + 0.103 * Math.cos(a), z - 0.142],
          0.01,
          0.012,
          "z",
          6,
        );
      }
      box(joints, steel, [s * 0.195, 0.402, z], [0.042, 0.119, 0.124], 0.017);
    }
    pipe(
      shield,
      alloy,
      [
        [s * 0.192, 0.347, 1.315],
        [s * 0.172, 0.349, 0.817],
        [s * 0.161, 0.346, 0.375],
      ],
      0.008,
      true,
    );
  }
  for (let j = 0; j < 7; j++)
    box(
      loom,
      trim,
      [-0.53, 1.221, 1.88 + j * 0.045],
      [0.245, 0.009, 0.014],
      0.004,
    );
  for (let j = 0; j < 3; j++)
    box(
      loom,
      ceramic,
      [-0.535, 1.245, 1.49 + j * 0.019],
      [0.133, 0.003, 0.009],
      0,
    );
  for (const z of [-0.96, -0.276]) {
    ring(shield, steel, [-0.323, 0.413, z], 0.105, 0.006);
    cyl(shield, alloy, [-0.323, 0.413, z], 0.11, 0.023, "z", 24);
  }
  for (const z of [-1.34, -0.164, 0.024]) {
    cyl(joints, trim, [0, 0.416, z], 0.075, 0.061, "z", 24);
    ring(joints, steel, [0, 0.416, z], 0.076, 0.008);
  }
  for (let j = 0; j < 9; j++)
    box(
      shield,
      steel,
      [-0.327, 0.517, -1.043 + j * 0.109],
      [0.281, 0.026, 0.071],
      0.012,
    );
  const rack = inferred("Steering rack"),
    harness = inferred("Harness clips"),
    ties = inferred("Chassis brackets"),
    duct = inferred("Charge plumbing"),
    cool = inferred("Radiator"),
    fuse = inferred("Fuse box");
  const hood = part(
    "Hood reinforcement",
    undefined,
    null,
    k.parts.get("Hood"),
    "Inferred",
  );
  function bolt(g, x, y, z, sign = 1, r = 0.011) {
    cyl(g, steel, [x, y, z], r * 1.48, 0.005);
    cyl(g, alloy, [x, y + sign * 0.006, z], r, 0.009, "y", 6);
  }
  cyl(rack, steel, [0, 0.41, front - 0.219], 0.036, 0.871, "x");
  for (const s of [-1, 1]) {
    pipe(
      rack,
      alloy,
      [
        [0, 0.41, front - 0.219],
        [s * 0.619, 0.398, front - 0.215],
        [s * 0.785, 0.405, front - 0.121],
      ],
      0.019,
    );
    for (let i = 0; i < 13; i++)
      cyl(
        rack,
        trim,
        [s * (0.338 + i * 0.013), 0.405, front - 0.217],
        0.045 - 0.0014 * i,
        0.011,
        "x",
        12,
      );
    for (const z of [front, rear]) {
      for (const dz of [-0.165, 0.165]) {
        const t = z + dz;
        pipe(
          ties,
          steel,
          [
            [s * 0.547, 0.358, t],
            [s * 0.764, 0.335, z],
            [s * 0.56, 0.481, t],
          ],
          0.025,
        );
        bolt(ties, s * 0.55, 0.337, t, -1, 0.021);
      }
    }
    for (let i = 0; i < 11; i++)
      bolt(ties, s * 0.496, 0.344, -2.264 + i * 0.448, -1, 0.018);
    for (let i = 0; i < 3; i++)
      pipe(
        ties,
        i === 1 ? alloy : black,
        [
          [s * 0.421, 0.433, -2.13],
          [s * 0.437, 0.389, -1],
          [s * 0.438, 0.379 + i * 0.021, 0.083],
          [s * 0.438, 0.397 + i * 0.02, 1.433],
        ],
        0.008,
        true,
      );
    for (let i = 0; i < 8; i++)
      bolt(ties, s * 0.407, 0.286, 1.461 + i * 0.117, -1);
    for (let j = 0; j < 4; j++) {
      const x = s * (0.121 + j * 0.025);
      pipe(
        harness,
        j % 2 ? trim : black,
        [
          [x, 1.237, 1.348],
          [x + 0.032, 1.269, 1.519],
          [x, 1.256, 1.721],
          [x - 0.044, 1.249, 1.971],
          [s * 0.279, 1.194, 2.064],
        ],
        0.009,
        true,
      );
    }
    for (let i = 0; i < 4; i++) {
      const z = 1.475 + 0.144 * i;
      box(harness, dark, [s * 0.139, 1.251, z], [0.065, 0.048, 0.057], 0.011);
      box(harness, steel, [s * 0.139, 1.275, z], [0.018, 0.009, 0.055]);
      bolt(harness, s * 0.064, 1.244, z);
    }
    for (let i = 0; i < 6; i++)
      bolt(harness, s * 0.293, 1.103, 1.445 + 0.111 * i);
    pipe(
      hood,
      silver,
      [
        [s * 0.661, 1.273, 1.296],
        [s * 0.594, 1.245, 2.133],
        [s * 0.426, 1.221, 2.354],
        [0, 1.219, 2.391],
      ],
      0.026,
      true,
    );
    pipe(
      hood,
      steel,
      [
        [s * 0.647, 1.269, 1.375],
        [s * 0.369, 1.24, 1.661],
        [s * 0.081, 1.221, 2.34],
      ],
      0.023,
      true,
    );
    for (let i = 0; i < 5; i++)
      bolt(hood, s * 0.611, 1.237, 1.368 + i * 0.154, -1);
  }
  box(
    hood,
    trim,
    [0, 1.281, 1.829],
    [1.114, 0.032, 0.847],
    0.014,
    [0.044, 0, 0],
  );
  for (let j = -3; j <= 3; j++)
    box(
      hood,
      dark,
      [j * 0.139, 1.256, 1.842],
      [0.098, 0.019, 0.507],
      0.009,
      [0.035, 0, 0.01],
    );
  box(cool, dark, [0, 0.93, 2.293], [1.24, 0.502, 0.071]);
  for (let i = -33; i <= 33; i++)
    box(cool, steel, [i * 0.016, 0.969, 2.253], [0.005, 0.442, 0.009], 0);
  for (const z of [1.729, 1.981]) {
    ring(duct, alloy, [-0.328, 1.069, z], 0.101, 0.013);
    ring(duct, black, [-0.328, 1.069, z + 0.033], 0.091, 0.012);
  }
  pipe(
    duct,
    black,
    [
      [0.238, 1.161, 1.592],
      [0.333, 1.226, 1.583],
      [0.352, 1.244, 1.951],
      [0.228, 1.162, 2.094],
      [0.131, 1.044, 2.257],
    ],
    0.042,
    true,
  );
  for (let i = 0; i < 18; i++)
    cyl(
      duct,
      i % 8 ? trim : alloy,
      [0.349, 1.245, 1.627 + i * 0.017],
      0.047,
      0.009,
      "z",
    );
  box(fuse, trim, [0.521, 1.238, 1.782], [0.245, 0.035, 0.332], 0.017);
  for (let i = 0; i < 8; i++)
    box(
      fuse,
      dark,
      [0.532, 1.256, 1.676 + i * 0.013],
      [0.159, 0.003, 0.006],
      0,
    );
  for (const x of [-0.604, -0.387]) {
    bolt(harness, x, 1.247, 1.414, 1, 0.016);
    pipe(
      harness,
      trim,
      [
        [x, 1.261, 1.411],
        [x - 0.05, 1.251, 1.372],
        [x - 0.031, 1.23, 1.294],
        [-0.604, 1.17, 1.273],
      ],
      0.013,
      true,
    );
  }
}
