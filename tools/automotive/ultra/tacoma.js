import * as T from "three";
import { workshop, pi, V, microfinish, occlusion, taper } from "./coachwork.js";
import { cabin, powertrain } from "./inspection.js";

export async function build({ baseline = false } = {}) {
  const spec = await (
    await fetch(new URL("./tacoma.json", import.meta.url))
  ).json();
  const kit = workshop(!baseline),
    {
      root,
      part,
      material,
      box,
      cyl,
      pipe,
      ring,
      panel,
      sheet,
      decal,
      finish,
    } = kit;
  root.name = "Toyota Tacoma 2024 — Automotive Ultra";
  root.userData.identity = spec;
  const wheelbase = spec.dimensionsInches.wheelbase * 0.0254,
    front = 1.78,
    rear = front - wheelbase;
  const silver = material("Celestial silver study", 0xb7bdc5, 0.265, 0.82, {
    clearcoat: 1,
    clearcoatRoughness: 0.115,
  });
  const trim = material("Textured graphite", 0x23262b, 0.47, 0.1),
    dark = material("Recess", 0x090b0d, 0.71),
    rubber = material("All terrain", 0x19191a, 0.78);
  const alloy = material("Machined alloy", 0xc2c4c6, 0.22, 0.9),
    black = material("Gloss black", 0x15171c, 0.26, 0.52),
    steel = material("Brushed steel", 0x64676b, 0.37, 0.8);
  const glass = material("Solar glass", 0x446075, 0.115, 0.26, {
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
    ior: 1.52,
    clearcoat: 1,
  });
  const led = material("Projector", 0xeffaff, 0.17, 0.5, {
    emissive: 0xd6efff,
    emissiveIntensity: 0.24,
  });
  const red = material("Tail lens", 0xba0611, 0.21, 0.3, {
    emissive: 0xff0311,
    emissiveIntensity: 0.14,
    clearcoat: 1,
  });
  const amber = material("Turn indicator", 0xe26c0c, 0.2, 0.3, {
    emissive: 0xe76706,
    emissiveIntensity: 0.3,
  });
  Object.assign(kit, {
    silver,
    trim,
    dark,
    rubber,
    alloy,
    black,
    steel,
    glass,
    led,
    red,
    amber,
    front,
    rear,
  });
  const body = part("Cab"),
    bed = part("Cargo bed"),
    nose = part("Front bumper"),
    back = part("Rear bumper"),
    face = part("Grille"),
    head = part("Headlights"),
    tail = part("Tail lights");
  const hood = part("Hood", [0, 1.335, 1.19], ["x", -1.13]);
  const gate = part("Tailgate", [0, 0.76, -2.61], ["x", -pi / 2]);
  const wind = part("Windshield"),
    rearGlass = part("Rear window");
  for (const s of [-1, 1]) {
    sheet(
      body,
      silver,
      [
        [1.11, 1.337, 0.808],
        [1.37, 1.36, 0.8],
        [2.158, 1.319, 0.765],
        [2.382, 1.297, 0.698],
        [2.508, 1.241, 0.62],
      ].map(([z, y, x]) => [
        [s * x, y, z],
        [s * (x + 0.034), y + 0.005, z],
        [s * 0.865, y - 0.013, z],
        [s * 0.913, y - 0.056, z],
        [s * 0.913, y - 0.133, z],
      ]),
    );
    box(body, trim, [s * 0.806, 1.292, 1.14], [0.146, 0.074, 0.153]);
    pipe(
      body,
      black,
      [
        [s * 0.8, 1.287, 1.136],
        [s * 0.721, 1.794, 0.52],
      ],
      0.032,
    );
  }
  // Stamped hood with raised shoulders and a dropped leading edge.
  const profile = [
    [-1, 0],
    [-0.94, 0.018],
    [-0.8, 0.025],
    [-0.7, 0.015],
    [-0.6, -0.012],
    [-0.54, -0.017],
    [0, -0.008],
    [0.54, -0.017],
    [0.6, -0.012],
    [0.7, 0.015],
    [0.8, 0.025],
    [0.94, 0.018],
    [1, 0],
  ];
  sheet(
    hood,
    silver,
    [
      [1.18, 1.356, 0.812],
      [1.36, 1.365, 0.806],
      [2.17, 1.332, 0.77],
      [2.39, 1.313, 0.724],
      [2.51, 1.28, 0.67],
      [2.56, 1.232, 0.607],
      [2.56, 1.211, 0.596],
    ].map(([z, y, w]) =>
      profile.map(([a, h]) => [a * w, y + h, z - 0.067 * a * a]),
    ),
  );
  if (baseline)
    panel(
      hood,
      trim,
      [
        [-0.73, 1.22],
        [0.73, 1.22],
        [0.62, 2.37],
        [-0.62, 2.37],
      ],
      "y",
      1.294,
      0.025,
      0.01,
    ).rotation.x = 0.043;
  for (const s of [-1, 1])
    pipe(
      hood,
      silver,
      [
        [0.65 * s, 1.319, 1.22],
        [0.56 * s, 1.27, 2.32],
        [0, 1.258, 2.41],
      ],
      0.023,
    );
  // Crown, header rails and pillars.
  if (!baseline) {
    // The pinched ends meet the pillars below the shoulder of the crown.
    const sections = [
      [-0.968, 1.819, 0.727],
      [-0.951, 1.864, 0.729],
      [-0.873, 1.892, 0.734],
      [-0.589, 1.896, 0.739],
      [0.208, 1.895, 0.751],
      [0.388, 1.883, 0.747],
      [0.508, 1.846, 0.74],
      [0.556, 1.801, 0.721],
    ];
    sheet(
      body,
      silver,
      sections.map(([z, y, w]) =>
        [-1, -0.988, -0.955, -0.86, -0.65, 0, 0.65, 0.86, 0.955, 0.988, 1].map(
          (t) => [
            w * t,
            y - 0.014 * t * t - 0.048 * Math.pow(t, 26),
            z - 0.037 * t * t * Math.max(0, z),
          ],
        ),
      ),
    );
    for (const s of [-1, 1]) {
      pipe(
        body,
        black,
        sections.slice(1, -1).map(([z, y, w]) => [s * w * 0.877, y - 0.016, z]),
        0.006,
        true,
        true,
      );
      pipe(
        body,
        silver,
        [
          [0.723 * s, 1.818, -0.938],
          [0.735 * s, 1.83, -0.635],
          [0.738 * s, 1.827, 0.28],
          [0.747 * s, 1.795, 0.497],
          [0.773 * s, 1.688, 0.661],
          [0.824 * s, 1.324, 1.146],
        ],
        0.032,
        true,
      );
    }
    const band = [-0.72, -0.652, -0.39, 0, 0.39, 0.652, 0.72];
    sheet(
      wind,
      black,
      [
        [1.82, 0.532],
        [1.784, 0.594],
        [1.755, 0.627],
      ].map(([h, z]) =>
        band.map((x) => [
          x,
          h + 0.013 * (1 - x * x),
          z + 0.055 * (1 - (x / 0.72) ** 2),
        ]),
      ),
    );
    for (const side of [-1, 1]) {
      const track = [-0.278, -0.174, 0, 0.165, 0.264].map((dx) => {
        const x = 0.327 * side + dx;
        return [
          x,
          1.362 + 0.044 * dx,
          1.128 + 0.054 * (1 - (x / 0.82) ** 2) - 0.072 * dx,
        ];
      });
      pipe(wind, trim, track, 0.008, true);
      pipe(wind, black, [[0.312 * side + 0.14, 1.344, 1.153], track[2]], 0.007);
    }
  } else box(body, silver, [0, 1.853, -0.19], [1.51, 0.09, 1.54], 0.044);
  if (baseline)
    for (const x of [-0.629, 0.629])
      box(body, black, [x, 1.899, -0.199], [0.023, 0.005, 1.382]);
  box(body, black, [0, 1.894, -0.742], [0.068, 0.026, 0.126]);
  box(body, trim, [0, 0.57, 0.03], [1.72, 0.12, 2.02], 0.035);
  box(body, trim, [0, 1.02, 1.105], [1.66, 0.118, 0.12]);
  box(body, silver, [0, 0.95, -0.965], [1.65, 0.74, 0.08]);
  box(rearGlass, glass, [0, 1.547, -0.95], [1.48, 0.463, 0.028]);
  for (const x of [-0.24, 0.24])
    box(rearGlass, black, [x, 1.548, -0.971], [0.024, 0.47, 0.025]);
  box(body, black, [0, 1.811, -0.964], [1.5, 0.076, 0.06]);
  box(tail, red, [0, 1.82, -1.001], [0.41, 0.037, 0.018]);
  sheet(
    wind,
    glass,
    [
      [0.51, 1.811, 0.71],
      [0.6, 1.77, 0.74],
      [1.138, 1.336, 0.825],
    ].map(([z, y, w]) =>
      [-1, -0.65, 0, 0.65, 1].map((k) => [w * k, y, z + 0.053 * (1 - k * k)]),
    ),
  );
  box(body, black, [0, 1.326, 1.15], [1.63, 0.035, 0.105]);
  for (const s of [-1, 1]) {
    if (baseline)
      pipe(
        body,
        silver,
        [
          [s * 0.726, 1.83, -0.95],
          [s * 0.736, 1.83, 0.47],
          [s * 0.828, 1.319, 1.153],
        ],
        0.053,
      );
    pipe(
      body,
      trim,
      [
        [s * 0.691, 1.802, 0.49],
        [s * 0.792, 1.31, 1.142],
      ],
      0.031,
    );
    box(body, silver, [s * 0.781, 1.55, -0.914], [0.14, 0.57, 0.148], 0.032, [
      0,
      0,
      s * 0.183,
    ]);
    box(body, trim, [s * 0.841, 0.937, -0.081], [0.074, 0.692, 0.069], 0.014);
    pipe(
      body,
      trim,
      [
        [s * 0.875, 1.261, -0.081],
        [s * 0.733, 1.797, -0.081],
      ],
      0.037,
    );
    pipe(
      body,
      silver,
      [
        [s * 0.83, 1.269, -0.935],
        [s * 0.743, 1.795, -0.935],
      ],
      0.058,
    );
    box(body, silver, [s * 0.847, 0.61, 0.053], [0.12, 0.139, 2.118], 0.029);
    pipe(
      body,
      black,
      [
        [s * 0.852, 0.484, 1.12],
        [s * 0.966, 0.48, 0.966],
        [s * 0.966, 0.48, -0.912],
        [s * 0.854, 0.484, -1.07],
      ],
      0.042,
    );
    for (const z of [-0.54, 0.58])
      box(body, trim, [s * 0.96, 0.511, z], [0.134, 0.03, 0.59]);
    // Front doors swing out about the forward pillar, independent rear joints.
    for (const f of [true, false]) {
      const hi = f ? 1.101 : -0.082,
        lo = f ? -0.074 : -0.914,
        mid = (hi + lo) / 2;
      const name = (f ? "Front " : "Rear ") + (s > 0 ? "left" : "right");
      const door = part(
        name + " door",
        [s * 0.906, 0.95, hi],
        ["y", -s * 1.12],
      );
      const window = part(name + " glass", [0, 0, 0], null, door);
      const edge = (z, y) => s * (0.908 - Math.max(y - 1.255, 0) * 0.286);
      const skin = baseline
        ? [
            [0.635, 0.865],
            [0.683, 0.898],
            [0.719, 0.906],
            [0.84, 0.927],
            [0.871, 0.924],
            [0.894, 0.912],
            [1.16, 0.921],
            [1.231, 0.915],
            [1.275, 0.895],
            [1.29, 0.869],
          ]
        : [
            [0.621, 0.862],
            [0.656, 0.881],
            [0.707, 0.902],
            [0.784, 0.918],
            [0.844, 0.922],
            [0.857, 0.922],
            [0.864, 0.918],
            [0.879, 0.912],
            [0.902, 0.91],
            [1.004, 0.92],
            [1.144, 0.924],
            [1.217, 0.919],
            [1.245, 0.912],
            [1.268, 0.899],
            [1.284, 0.877],
          ];
      sheet(
        door,
        silver,
        skin.map(([y, x]) =>
          (baseline
            ? [lo, mid, hi]
            : [lo, lo + 0.009, lo + 0.065, mid, hi - 0.09, hi - 0.008, hi]
          ).map((z) => [
            s *
              (x +
                (baseline
                  ? z === mid
                    ? 0.005
                    : 0
                  : 0.004 * Math.cos((z - mid) * 2.4) -
                    (z === hi || z === lo ? 0.008 : 0))),
            y + (y > 0.8 && y < 0.91 ? -0.024 * z : 0),
            z,
          ]),
        ),
      );
      box(
        door,
        trim,
        [s * 0.846, 0.952, mid],
        [0.081, 0.64, hi - lo - 0.003],
        0.021,
      );
      for (const z of [lo, hi])
        sheet(
          door,
          silver,
          skin.map(([y, x]) => [
            [s * 0.873, y, z],
            [s * x, y + (y > 0.8 && y < 0.91 ? -0.024 * z : 0), z],
          ]),
        );
      if (!baseline) {
        for (const z of [lo, hi])
          pipe(
            door,
            dark,
            [
              [s * 0.851, 0.641, z],
              [s * 0.856, 1.246, z],
            ],
            0.006,
          );
        for (const y of [0.781, 1.094]) {
          box(
            door,
            steel,
            [s * 0.866, y, hi - 0.027],
            [0.037, 0.061, 0.047],
            0.007,
          );
          cyl(door, alloy, [s * 0.886, y, hi - 0.007], 0.011, 0.076);
        }
        pipe(
          door,
          trim,
          [
            [s * 0.927, 1.196, lo + 0.079],
            [s * 0.951, 1.195, lo + 0.109],
            [s * 0.956, 1.197, lo + 0.216],
            [s * 0.93, 1.194, lo + 0.253],
          ],
          0.019,
          true,
        );
      }
      const top = f ? 0.468 : hi - 0.018,
        end = f ? lo + 0.02 : lo + 0.099;
      const corners = [
        [lo, 1.281],
        [hi, 1.281],
        [top, 1.786],
        [end, 1.786],
      ].map(([z, y]) => [edge(z, y), y, z]);
      if (!baseline) {
        const q = f ? hi - 0.031 : hi - 0.038;
        const u = f ? top + 0.031 : top - 0.011;
        const outline = [
          [lo + 0.012, 1.289],
          [q, 1.289],
          [q - (q - u) * 0.41, 1.495],
          [u, 1.753],
          [u - 0.051, 1.778],
          [end + 0.042, 1.781],
          [end, 1.757],
          [lo + 0.004, 1.357],
          [lo + 0.012, 1.289],
        ].map(([z, y]) => [edge(z, y) + s * 0.004, y, z]);
        pipe(door, trim, outline, 0.016);
        const pillar = f ? lo + 0.03 : hi - 0.026;
        sheet(
          door,
          black,
          [1.29, 1.755, 1.784].map((y) =>
            [-0.037, 0.037].map((d) => [
              edge(pillar, y) + s * 0.005,
              y,
              pillar + d,
            ]),
          ),
        );
        const instep = f ? 0.32 : 0.184;
        sheet(
          door,
          silver,
          [
            [0.642, 0.906],
            [0.675, 0.922],
            [0.711, 0.926],
            [0.797, 0.924],
            [0.826, 0.917],
          ].map(([h, w]) =>
            [lo + 0.01, lo + 0.036, mid, hi - 0.038, hi - 0.01].map((t) => [
              s * (w + 0.004 * Math.cos((t - mid) * 2.8)),
              h - t * 0.02,
              t,
            ]),
          ),
        );
        pipe(
          door,
          trim,
          [
            [s * 0.734, 0.782, lo + 0.094],
            [s * 0.727, 0.857, lo + instep],
            [s * 0.727, 0.954, mid + 0.083],
            [s * 0.743, 0.996, hi - 0.113],
          ],
          0.024,
          true,
        );
        pipe(
          door,
          steel,
          [
            [s * 0.747, 1.135, mid + 0.062],
            [s * 0.739, 1.12, mid + 0.106],
            [s * 0.74, 1.12, mid + 0.195],
            [s * 0.757, 1.145, mid + 0.215],
          ],
          0.012,
          true,
        );
      }
      sheet(window, glass, [
        [corners[0], corners[1]],
        [corners[3], corners[2]],
      ]);
      pipe(door, black, [...corners, corners[0]], 0.024);
      pipe(door, silver, [corners[3], corners[2], corners[1]], 0.019);
      box(
        door,
        black,
        [s * 0.927, 1.183, lo + 0.164],
        [0.026, 0.065, 0.18],
        0.026,
      );
      box(
        door,
        trim,
        [s * 0.949, 1.194, lo + 0.164],
        [0.038, 0.034, 0.196],
        0.015,
      );
      box(
        door,
        trim,
        [s * 0.793, 1.21, mid],
        [0.056, 0.1, hi - lo - 0.032],
        0.021,
      );
      pipe(
        door,
        steel,
        [
          [s * 0.752, 1.147, lo + 0.06],
          [s * 0.752, 1.147, mid],
          [s * 0.752, 1.172, hi - 0.057],
        ],
        0.005,
      );
      for (let j = 0; j < 4; j++)
        box(
          door,
          steel,
          [s * 0.762, 1.052, mid + 0.049 * j],
          [0.032, 0.011, 0.029],
        );
      for (let j = 0; j < 9; j++)
        box(
          door,
          trim,
          [s * 0.748, 0.692 + j * 0.014, mid + 0.169],
          [0.01, 0.006, 0.169],
        );
      box(
        door,
        black,
        [s * 0.779, 1.006, mid],
        [0.1, 0.084, (hi - lo) * 0.78],
        0.031,
      );
      box(door, steel, [s * 0.79, 1.156, mid + 0.12], [0.049, 0.032, 0.158]);
      box(
        door,
        dark,
        [s * 0.79, 0.749, mid],
        [0.079, 0.139, (hi - lo) * 0.76],
        0.028,
      );
      if (f) {
        decal(door, "T A C O M A", [s * 0.931, 0.79, 0.74], 0.355, 0.062, [
          0,
          (s * pi) / 2,
          0,
        ]);
        const mirror = part(
          name + " mirror",
          [s * 0.89, 1.297, 0.907],
          ["y", s * 1.22],
          door,
        );
        pipe(
          mirror,
          black,
          [
            [s * 0.874, 1.305, 0.915],
            [s * 1.027, 1.37, 0.896],
          ],
          0.034,
        );
        box(
          mirror,
          trim,
          [s * 1.025, 1.419, 0.913],
          [0.254, 0.172, 0.139],
          0.053,
        );
        box(
          mirror,
          silver,
          [s * 1.025, 1.449, 0.932],
          [0.25, 0.113, 0.118],
          0.047,
        );
        box(mirror, alloy, [s * 1.025, 1.425, 0.84], [0.224, 0.124, 0.015]);
      }
    }
    if (!baseline && s === 1) {
      const outline = [
        [0.071, -0.068],
        [0.09, -0.042],
        [0.089, 0.047],
        [0.065, 0.073],
        [-0.062, 0.073],
        [-0.085, 0.045],
        [-0.085, -0.043],
        [-0.064, -0.068],
        [0.071, -0.068],
      ];
      pipe(
        bed,
        trim,
        outline.map(([z, y]) => [0.937, 1.173 + y, -1.23 + z]),
        0.0026,
        true,
      );
    }
    // Fenders follow a flattened octagonal wheel opening.
    for (const z of [front, rear]) {
      const f = z === front,
        g = f ? body : bed;
      const arch = [
        [-0.556, 0.55],
        [-0.519, 0.81],
        [-0.395, 0.926],
        [-0.268, 0.971],
        [0.268, 0.971],
        [0.395, 0.926],
        [0.519, 0.81],
        [0.556, 0.55],
      ];
      const start = f ? 1.11 : -2.582,
        stop = f ? 2.416 : -1.033;
      const poly = [
        [start, 0.56],
        ...arch.map(([a, y]) => [z + a, y]),
        [stop, 0.56],
        [stop, f ? 1.21 : 1.333],
        [start, f ? 1.345 : 1.333],
      ];
      panel(g, silver, poly, "x", s * 0.85, 0.133, 0.009);
      if (!baseline) {
        // Rolled shoulder over the inner fender, following the wheel opening.
        sheet(
          g,
          silver,
          arch.map(([a, y], i) => {
            const end = i === 0 || i === 7;
            const ground = end ? 0.55 : y + 0.039;
            const far = end ? 0.58 : y + 0.127;
            return [
              [0.93, ground, 0.04],
              [0.976, ground + 0.02, 0.08],
              [0.978, far, 0.117],
              [0.944, far + 0.051, 0.11],
              [0.926, far + 0.082, 0.092],
            ].map(([x, h, d]) => [s * x, h, z + a * (1 + d)]);
          }),
        );
      }
      const lower = f ? 1.052 : 1.057;
      const contour = f
        ? [
            [1.11, 1.332],
            [1.58, 1.301],
            [2.16, 1.264],
            [2.416, 1.216],
          ]
        : [
            [start, 1.333],
            [z - 0.31, 1.333],
            [z + 0.35, 1.333],
            [stop, 1.333],
          ];
      sheet(
        g,
        silver,
        contour.map(([t, y]) =>
          [
            [baseline ? 0.916 : 0.927, lower],
            [baseline ? 0.949 : 0.935, lower + 0.04],
            [baseline ? 0.944 : 0.934, y - 0.1],
            [0.928, y - 0.035],
            [0.905, y],
          ].map(([x, h]) => [s * x, h, t]),
        ),
      );
      for (const t of [start, stop])
        box(g, silver, [s * 0.92, 1.134, t], [0.041, 0.143, 0.016]);
      const arc = arch.map(([a, y]) => [s * 0.954, y, z + a]);
      for (const [a, b, offset] of [
        [0.9, 0.93, 0.074],
        [0.93, 0.987, 0.063],
        [0.987, 0.987, -0.038],
        [0.987, 0.721, -0.039],
      ]) {
        const rows = [a, b].map((x, j) =>
          arc.map(([, y, t], i) => {
            const d = j
              ? offset
              : a === 0.9
                ? 0.086
                : a === 0.93
                  ? 0.074
                  : offset === -0.038
                    ? 0.063
                    : -0.038;
            return [
              s * x,
              y + (i === 0 || i === 7 ? 0 : d),
              t + d * (t - z) * 1.65,
            ];
          }),
        );
        sheet(g, trim, rows);
      }
      sheet(
        g,
        dark,
        [[0.945, 0.62]]
          .flat()
          .map((x) => arc.map(([, y, t]) => [s * x, y - 0.014, t])),
      );
      box(g, trim, [s * 0.85, 0.503, z - 0.537], [0.242, 0.292, 0.034]);
    }
    if (baseline)
      box(
        bed,
        silver,
        [s * 0.827, 0.687, -1.083],
        [0.183, 0.247, 0.176],
        0.031,
      );
    if (!baseline) {
      box(bed, dark, [s * 0.692, 0.811, -1.118], [0.198, 0.439, 0.148], 0.057);
      for (let j = 0; j < 9; j++)
        box(
          bed,
          trim,
          [s * 0.711, 1.124, -1.194 - j * 0.15],
          [0.032, 0.293, 0.044],
          0.016,
        );
      for (const t of [-1.229, -2.387]) {
        ring(bed, steel, [s * 0.686, 1.191, t], 0.035, 0.007, "x");
        box(bed, black, [s * 0.709, 1.213, t], [0.036, 0.063, 0.101]);
      }
      box(tail, red, [s * 0.903, 1.051, -2.569], [0.061, 0.459, 0.141], 0.03);
      for (let i = 0; i < 14; i++)
        box(
          tail,
          red,
          [s * 0.853, 0.843 + i * 0.028, -2.67],
          [0.081, 0.009, 0.01],
          0.004,
        );
      pipe(
        tail,
        red,
        [
          [s * 0.773, 0.833, -2.687],
          [s * 0.896, 0.844, -2.683],
          [s * 0.895, 1.213, -2.685],
          [s * 0.774, 1.235, -2.684],
        ],
        0.013,
      );
    }
    box(bed, trim, [s * 0.846, 1.342, -1.813], [0.174, 0.041, 1.575]);
    box(bed, trim, [s * 0.753, 1.031, -1.821], [0.073, 0.6, 1.576]);
    box(bed, trim, [s * 0.653, 0.862, rear], [0.193, 0.289, 0.957], 0.083);
    decal(bed, "TRD  OFF ROAD", [s * 0.949, 1.232, -2.307], 0.427, 0.083, [
      0,
      (s * pi) / 2,
      0,
    ]);
    box(tail, black, [s * 0.818, 1.027, -2.59], [0.214, 0.537, 0.109], 0.041);
    box(tail, red, [s * 0.82, 1.036, -2.616], [0.195, 0.492, 0.101], 0.042);
    box(tail, trim, [s * 0.76, 1.042, -2.657], [0.07, 0.318, 0.044]);
    box(tail, led, [s * 0.826, 1.018, -2.672], [0.123, 0.022, 0.018]);
    box(back, silver, [s * 0.697, 0.581, -2.562], [0.442, 0.261, 0.255], 0.046);
    box(back, trim, [s * 0.692, 0.716, -2.565], [0.461, 0.052, 0.267], 0.023);
  }
  box(bed, trim, [0, 0.729, -1.817], [1.53, 0.08, 1.571]);
  box(bed, trim, [0, 1.036, -1.064], [1.623, 0.598, 0.069]);
  for (let i = -14; i <= 14; i++)
    box(bed, dark, [i * 0.046, 0.781, -1.825], [0.023, 0.026, 1.432]);
  box(gate, silver, [0, 1.035, -2.604], [1.398, 0.544, 0.115], 0.028);
  box(gate, trim, [0, 1.32, -2.604], [1.414, 0.036, 0.137]);
  box(gate, trim, [0, 1.026, -2.543], [1.383, 0.527, 0.02]);
  box(gate, black, [0, 1.202, -2.672], [0.241, 0.094, 0.051]);
  decal(gate, "T A C O M A", [0, 0.939, -2.665], 1.128, 0.123, [0, pi, 0]);
  box(back, trim, [0, 0.531, -2.59], [1.24, 0.224, 0.217], 0.038);
  box(back, dark, [0, 0.606, -2.684], [0.465, 0.224, 0.041]);
  decal(
    back,
    "FLINT",
    [0, 0.605, -2.707],
    0.305,
    0.119,
    [0, pi, 0],
    "#eeeeee",
    "#232832",
  );
  fascia(kit, face, nose, head);
  wheels(kit);
  cabin(kit);
  powertrain(kit);
  for (const m of [
    trim,
    rubber,
    kit.mats["Black upholstery"],
    kit.mats["Floor carpet"],
  ])
    microfinish(m, "grain", 0.17, 4);
  microfinish(kit.mats["Woven insert"], "weave", 0.38, 3);
  microfinish(silver, "paint", 0.089, 7);
  if (!baseline) {
    silver.color.set(0xc4c9d0);
    silver.roughness = 0.31;
    silver.metalness = 0.61;
    silver.clearcoatRoughness = 0.112;
    steel.anisotropy = 0.36;
    glass.color.set(0x273842);
    glass.opacity = 0.49;
    glass.roughness = 0.061;
    glass.metalness = 0.075;
    trim.color.set(0x191b1f);
    rubber.color.set(0x353739);
  }
  const result = finish();
  result.baseline = baseline;
  if (!baseline) {
    taper(root, [
      [0.47, 2.307, 1.69],
      [0.662, 2.371, 1.62],
    ]);
    occlusion(result.root);
  }
  const bounds = new T.Box3().setFromObject(root, true);
  if (
    Math.abs(front - rear - 3.35026) > 0.001 ||
    Math.abs(bounds.min.y) > 0.012 ||
    Math.abs(bounds.max.z - bounds.min.z - 5.4102) > 0.055 ||
    bounds.max.y < 1.89
  )
    throw Error("Vehicle dimension check failed " + JSON.stringify(bounds));
  return result;
}
function fascia(k, g, b, l) {
  const {
    box,
    pipe,
    ring,
    panel,
    trim,
    dark,
    black,
    silver,
    alloy,
    amber,
    led,
    steel,
  } = k;
  const hex = [
    [0.554, 1.218],
    [0.742, 1.046],
    [0.74, 0.91],
    [0.634, 0.794],
    [-0.634, 0.794],
    [-0.74, 0.91],
    [-0.742, 1.046],
    [-0.554, 1.218],
  ];
  panel(g, silver, hex, "z", 2.491, 0.201, 0.029);
  panel(
    g,
    trim,
    hex.map(([x, y]) => [x * 0.943, 1 + (y - 1) * 0.878]),
    "z",
    2.606,
    0.016,
    0.015,
  );
  panel(
    g,
    dark,
    hex.map(([x, y]) => [x * 0.892, 1 + (y - 1) * 0.784]),
    "z",
    2.626,
    0.018,
    0.008,
  );
  for (let j = 0; j < 6; j++)
    for (let i = -5; i <= 5; i++) {
      const x = (k.refined ? 0.208 : 0.112) * (i + (j % 2) * 0.5),
        y = (k.refined ? 0.845 : 0.863) + j * (k.refined ? 0.044 : 0.05);
      if (Math.abs(x) > (k.refined ? 0.568 : 0.588) - Math.max(y - 1, 0) * 0.83)
        continue;
      const points = (
        k.refined
          ? [
              [-0.065, 0],
              [-0.039, 0.044],
              [0.039, 0.044],
              [0.065, 0],
            ]
          : [
              [-0.056, 0],
              [-0.035, 0.024],
              [0.035, 0.024],
              [0.056, 0],
            ]
      ).map(([a, h]) => [x + a, y + h, 2.648]);
      if (k.refined) {
        // Each row supplies the upper edges of the cells below it.
        // Half-pitch staggering makes adjacent rows share the diagonal ends.
        k.sheet(
          g,
          trim,
          [
            points,
            points.map(([x, y, z]) => [x, y + 0.007, z + 0.007]),
            points.map(([x, y, z]) => [x, y + 0.013, z - 0.012]),
          ],
          false,
        );
        continue;
      }
      pipe(g, black, points, 0.007);
      pipe(
        g,
        trim,
        points.map(([x, y, z]) => [
          x,
          2 * ((k.refined ? 0.845 : 0.863) + j * (k.refined ? 0.044 : 0.05)) -
            y,
          z,
        ]),
        0.005,
      );
    }
  box(g, trim, [0, 1.087, 2.65], [0.942, 0.096, 0.035], 0.015);
  box(g, black, [0, 1.073, 2.667], [0.279, 0.141, 0.022], 0.04);
  badge(k, g, [0, 1.061, 2.687], 1);
  box(
    b,
    trim,
    [0, 0.603, k.refined ? 2.481 : 2.533],
    [k.refined ? 1.45 : 1.76, 0.364, 0.22],
    0.065,
  );
  panel(
    b,
    silver,
    [
      [-0.615, 0.866],
      [0.615, 0.866],
      [k.refined ? 0.612 : 0.729, 0.793],
      [0.603, 0.757],
      [-0.603, 0.757],
      [k.refined ? -0.612 : -0.73, 0.793],
    ],
    "z",
    2.608,
    0.108,
    0.012,
  );
  panel(
    b,
    dark,
    [
      [-0.519, 0.763],
      [0.519, 0.763],
      [0.712, 0.477],
      [-0.712, 0.477],
    ],
    "z",
    2.65,
    0.033,
    0.009,
  );
  box(b, trim, [0, 0.533, 2.658], [1.232, 0.095, 0.069], 0.022);
  box(b, steel, [0, 0.437, 2.443], [1.18, 0.062, 0.427], 0.028, [-0.236, 0, 0]);
  for (let i = -3; i <= 3; i++)
    box(
      b,
      trim,
      [i * 0.139, 0.433, 2.551],
      [0.077, 0.035, 0.26],
      0.012,
      [-0.24, 0, 0],
    );
  for (const s of [-1, 1]) {
    if (k.refined) {
      const lens = k.material("Optical cover " + s, 0x9ab6ce, 0.042, 0.04, {
        transparent: true,
        depthWrite: false,
        opacity: 0.19,
        clearcoat: 1,
      });
      k.sheet(
        l,
        lens,
        [
          [1.047, 0.707, 0.881],
          [1.084, 0.689, 0.91],
          [1.176, 0.607, 0.919],
          [1.203, 0.583, 0.913],
        ].map(([y, x, e]) => [
          [s * x, y, 2.617],
          [s * (x + 0.077), y, 2.628],
          [s * (e - 0.02), y, 2.625],
          [s * e, y, 2.569],
          [s * 0.923, y, 2.386],
        ]),
      );
      // The reflector is inboard. The turn signal wraps around the fender.
      const cavity = [
        [0.662, 1.16],
        [0.887, 1.175],
        [0.865, 1.069],
        [0.743, 1.063],
      ];
      panel(
        l,
        dark,
        cavity.map(([x, y]) => [x * s, y]),
        "z",
        2.598,
        0.012,
        0.003,
      );
      for (let i = 0; i < 2; i++) {
        const y = 1.105 + i * 0.032,
          x = 0.768 - i * 0.014;
        const bezel = [
          [x - 0.04, y + 0.014],
          [x + 0.038, y + 0.014],
          [x + 0.031, y - 0.013],
          [x - 0.019, y - 0.013],
        ];
        panel(
          l,
          alloy,
          bezel.map(([u, v]) => [s * u, v]),
          "z",
          2.607,
          0.012,
          0.001,
        );
        for (let j = -2; j <= 2; j++) {
          box(
            l,
            steel,
            [s * (x + j * 0.009), y, 2.615],
            [0.007, 0.021, 0.004],
            0.001,
            [0, 0.32 * s * j, 0],
          );
        }
        box(l, led, [x * s, y, 2.618], [0.045, 0.007, 0.004], 0.002);
      }
      for (let j = 0; j < 8; j++) {
        box(
          l,
          steel,
          [s * (0.803 + 0.008 * j), 1.117, 2.609],
          [0.006, 0.063, 0.009],
          0.001,
          [0, 0.35 * s, 0],
        );
        box(
          l,
          amber,
          [s * (0.865 + 0.004 * j), 1.129, 2.619 - 0.003 * j],
          [0.004, 0.042, 0.013],
          0.001,
        );
      }
      for (const y of [1.08, 1.156])
        pipe(
          l,
          alloy,
          [
            [s * (y > 1.1 ? 0.686 : 0.756), y, 2.616],
            [s * 0.867, y + 0.004, 2.613],
            [s * 0.897, y + 0.014, 2.574],
          ],
          0.002,
        );
      k.sheet(
        b,
        silver,
        [
          [0.437, 0.687, 0.794],
          [0.499, 0.704, 0.865],
          [0.616, 0.657, 0.93],
          [0.744, 0.598, 0.94],
          [0.795, 0.593, 0.926],
          [0.824, 0.623, 0.91],
        ].map(([h, x, e]) => [
          [s * x, h, 2.656],
          [s * (x + 0.038), h, 2.659],
          [s * (e - 0.04), h, 2.646],
          [s * e, h, 2.588],
          [s * (e - 0.034), h, 2.321],
        ]),
      );
      k.sheet(
        b,
        silver,
        [
          [0.824, 0.865, 2.622],
          [0.859, 0.872, 2.59],
          [0.992, 0.881, 2.579],
          [1.036, 0.895, 2.577],
        ].map(([y, x, z]) => [
          [s * x, y, z],
          [s * (x + 0.022), y + 0.001, z - 0.008],
          [s * 0.927, y + 0.016, z - 0.073],
          [s * 0.932, y + 0.031, 2.371],
        ]),
      );
      k.sheet(
        b,
        silver,
        [
          [0.461, 0.714],
          [0.641, 0.609],
          [0.746, 0.554],
          [0.786, 0.606],
        ].map(([y, x]) => [
          [x * s, y, 2.681],
          [(x + 0.029) * s, y + 0.002, 2.687],
          [(x + 0.059) * s, y + 0.003, 2.666],
          [(x + 0.092) * s, y + 0.02, 2.644],
        ]),
      );
      k.cyl(b, steel, [s * 0.781, 0.665, 2.657], 0.017, 0.005, "z");
    }
    const shape = (group, m, p, z, d, bevel = 0.008) =>
      panel(
        group,
        m,
        p.map(([x, y]) => [s * x, y]),
        "z",
        z,
        d,
        bevel,
      );
    shape(
      b,
      silver,
      [
        [0.55, 0.806],
        [k.refined ? 0.881 : 0.907, 0.859],
        [k.refined ? 0.871 : 0.921, 0.547],
        [0.769, 0.432],
        [0.691, 0.457],
      ],
      k.refined ? 2.396 : 2.444,
      0.301,
      0.024,
    );
    shape(
      b,
      silver,
      [
        [0.56, 0.802],
        [0.64, 0.809],
        [0.81, 0.452],
        [0.719, 0.456],
      ],
      k.refined ? 2.522 : 2.582,
      0.135,
    );
    shape(
      b,
      silver,
      [
        [0.669, 0.796],
        [0.901, 0.82],
        [0.89, 1.12],
        [0.69, 1.087],
      ],
      2.402,
      0.23,
    );
    shape(
      l,
      trim,
      [
        [0.728, 1.028],
        [0.877, 1.025],
        [0.873, 0.833],
        [0.697, 0.834],
      ],
      2.54,
      0.041,
    );
    for (let j = 0; j < 6; j++)
      box(l, black, [s * 0.8, 0.85 + j * 0.026, 2.566], [0.128, 0.01, 0.022]);
    shape(
      l,
      black,
      [
        [0.568, 1.201],
        [0.902, 1.218],
        [0.905, 1.09],
        [0.853, 1.02],
        [0.719, 1.017],
      ],
      2.465,
      0.206,
      0.016,
    );
    shape(
      l,
      steel,
      [
        [0.645, 1.17],
        [0.909, 1.191],
        [0.87, 1.065],
        [0.734, 1.054],
      ],
      2.58,
      0.017,
    );
    if (!k.refined)
      for (let i = 0; i < 3; i++) {
        box(
          l,
          black,
          [s * (0.736 + i * 0.051), 1.111, 2.594],
          [0.051, 0.066, 0.025],
        );
        box(
          l,
          i ? led : amber,
          [s * (0.736 + i * 0.051), 1.111, 2.611],
          [0.037, 0.031, 0.016],
        );
      }
    pipe(
      l,
      led,
      [
        [s * 0.65, 1.173, 2.604],
        [s * 0.892, 1.19, 2.604],
        [s * 0.914, 1.18, 2.555],
        [s * 0.917, 1.2, 2.33],
      ],
      0.008,
    );
    box(l, amber, [s * 0.916, 1.141, 2.456], [0.019, 0.032, 0.154]);
    box(l, black, [s * 0.419, 0.669, 2.676], [0.224, 0.085, 0.042], 0.018);
    for (let i = 0; i < 4; i++)
      box(
        l,
        led,
        [s * (0.359 + i * 0.039), 0.665, 2.702],
        [0.032, 0.027, 0.012],
      );
    box(
      b,
      silver,
      [s * 0.727, 1.213, 2.313],
      [0.323, 0.061, 0.325],
      0.048,
      [0.109, 0, 0],
    );
  }
}
export function badge(k, g, [x, y, z], scale) {
  for (const [dx, dy, w, h] of [
    [0, 0, 1, 0.667],
    [0, -0.005, 0.313, 0.61],
    [0, 0.029, 0.76, 0.316],
  ])
    k.ring(
      g,
      k.alloy,
      [x + dx * scale, y + dy * scale, z],
      0.089 * scale,
      0.008 * scale,
      "z",
      [w, h, 1],
    );
}
function wheels(k) {
  const {
    part,
    front,
    rear,
    ring,
    box,
    pipe,
    cyl,
    rubber,
    trim,
    alloy,
    steel,
    black,
    dark,
    red,
  } = k;
  for (const s of [-1, 1])
    for (const a of [front, rear]) {
      const f = a === front,
        x = s * 0.819,
        y = 0.408,
        n = (f ? "Front " : "Rear ") + (s > 0 ? "left" : "right");
      const axle = part(n + " hub", [x, y, a], f ? ["y", 0.44] : null);
      const wheel = part(n + " wheel", [x, y, a], ["x", pi * 2], axle);
      const tire = part(n + " tire", [x, y, a], null, wheel);
      const brake = part(n + " brake", [x, y, a], null, axle, "Inferred");
      if (k.refined) {
        const section = [
          [0.218, -0.108],
          [0.228, -0.131],
          [0.248, -0.137],
          [0.296, -0.141],
          [0.353, -0.128],
          [0.389, -0.112],
          [0.398, -0.087],
          [0.399, 0],
          [0.398, 0.087],
          [0.389, 0.112],
          [0.353, 0.128],
          [0.296, 0.141],
          [0.248, 0.137],
          [0.228, 0.131],
          [0.218, 0.108],
          [0.218, -0.108],
        ];
        k.add(
          tire,
          rubber,
          new T.LatheGeometry(
            section.map(([r, w]) => new T.Vector2(r, w)),
            96,
          ),
          [x, y, a],
          [0, 0, pi / 2],
        );
        for (const r of [0.235, 0.245, 0.294, 0.325, 0.331])
          ring(
            tire,
            rubber,
            [x + s * (r > 0.31 ? 0.134 : 0.137), y, a],
            r,
            0.0025,
            "x",
          );
        for (let i = 0; i < 120; i++) {
          const t = (i * pi) / 60;
          box(
            tire,
            rubber,
            [x + s * 0.134, y + 0.327 * Math.cos(t), a + 0.327 * Math.sin(t)],
            [0.006, 0.036, 0.005],
            0,
            [t, 0, 0.23 * s],
          );
        }
      } else {
        cyl(tire, rubber, [x, y, a], 0.394, 0.224, "x", 64);
        for (const side of [-1, 1]) {
          ring(tire, rubber, [x + side * 0.069, y, a], 0.324, 0.075, "x");
          for (let i = 0; i < 3; i++)
            ring(
              tire,
              rubber,
              [x + side * 0.141, y, a],
              0.303 + i * 0.015,
              0.0025,
              "x",
            );
        }
      }
      const tread = part(n + " tread", [x, y, a], null, wheel);
      for (let i = 0; i < 56; i++)
        for (let j = -2; j <= 2; j++) {
          const t = (2 * pi * (i + 0.32 * (j % 2))) / 56,
            R = Math.abs(j) === 2 ? 0.382 : 0.398;
          box(
            tread,
            rubber,
            [x + j * 0.046, y + R * Math.cos(t), a + R * Math.sin(t)],
            [0.043, 0.02, 0.034],
            0,
            [t, (j % 2 ? 1 : -1) * 0.24, 0],
          );
        }
      const rim = x + s * 0.111;
      if (k.refined) {
        cyl(wheel, dark, [x, y, a], 0.221, 0.038, "x", 64);
        for (const r of [0.13, 0.135, 0.14, 0.151, 0.158, 0.166])
          ring(brake, alloy, [rim + s * 0.022, y, a], r, 0.0011, "x");
        for (let j = 0; j < 22; j++) {
          const t = (j * pi) / 11;
          cyl(
            brake,
            dark,
            [rim + s * 0.022, y + 0.145 * Math.cos(t), a + 0.145 * Math.sin(t)],
            0.004,
            0.003,
            "x",
            8,
          );
        }
      } else cyl(wheel, dark, [x + s * 0.114, y, a], 0.23, 0.018, "x", 48);
      cyl(brake, steel, [rim + s * 0.015, y, a], 0.17, 0.013, "x", 48);
      box(brake, trim, [rim + s * 0.021, y, a - 0.142], [0.04, 0.128, 0.065]);
      if (k.refined) {
        alloyWheel(k, wheel, brake, tire, s, x, y, a);
        continue;
      }
      ring(wheel, alloy, [rim + s * 0.034, y, a], 0.216, 0.011, "x");
      cyl(wheel, black, [rim + s * 0.038, y, a], 0.091, 0.041, "x");
      cyl(wheel, trim, [rim + s * 0.062, y, a], 0.043, 0.008, "x");
      for (let i = 0; i < 6; i++) {
        const t = (i * pi) / 3;
        cyl(
          wheel,
          alloy,
          [rim + s * 0.062, y + Math.cos(t) * 0.067, a + Math.sin(t) * 0.067],
          0.012,
          0.012,
          "x",
          6,
        );
        for (const d of [-1, 1]) {
          const h = t + d * 0.237,
            q = [
              rim + s * 0.036,
              y + 0.145 * Math.cos(h),
              a + 0.145 * Math.sin(h),
            ];
          box(wheel, black, q, [0.037, 0.155, 0.042], 0.007, [
            h + d * 0.182,
            0,
            0,
          ]);
          box(
            wheel,
            alloy,
            [q[0] + s * 0.021, q[1], q[2]],
            [0.005, 0.144, 0.015],
            0.002,
            [h + d * 0.182, 0, 0],
          );
        }
      }
    }
}

// Independent casting, diamond-cut face, lug seats and stationary caliper.
// Profiles are reference estimates in metres, not a supplier CAD pattern.
function alloyWheel(k, wheel, brake, tire, s, x, y, z) {
  const { panel, cyl, ring, box, alloy, steel, black, dark, trim } = k;
  const cast =
    k.mats["Graphite casting"] ||
    k.material("Graphite casting", 0x383a3c, 0.36, 0.61);
  const at = (d) => x + s * d;
  const polar = (t, r, u = 0) => [
    z + r * Math.sin(t) + u * Math.cos(t),
    y + r * Math.cos(t) - u * Math.sin(t),
  ];
  const point = (t, r, d) => {
    const [a, b] = polar(t, r);
    return [at(d), b, a];
  };
  ring(wheel, cast, [at(0.139), y, z], 0.206, 0.017, "x");
  ring(wheel, alloy, [at(0.154), y, z], 0.213, 0.007, "x");
  ring(wheel, black, [at(0.151), y, z], 0.198, 0.005, "x");
  cyl(wheel, cast, [at(0.143), y, z], 0.095, 0.036, "x", 64);
  cyl(wheel, black, [at(0.164), y, z], 0.046, 0.009, "x", 48);
  ring(wheel, steel, [at(0.169), y, z], 0.045, 0.002, "x");
  k.decal(
    wheel,
    "TRD",
    [at(0.17), y, z],
    0.073,
    0.026,
    [0, (s * pi) / 2, 0],
    "#fa2438",
  );
  for (let i = 0; i < 6; i++) {
    const t = (i * pi) / 3;
    const spoke = (m, pts, d, w, b) =>
      panel(
        wheel,
        m,
        pts.map(([r, u]) => polar(t, r, u)),
        "x",
        at(d),
        w,
        b,
      );
    spoke(
      cast,
      [
        [0.067, -0.051],
        [0.111, -0.05],
        [0.17, -0.07],
        [0.196, -0.048],
        [0.114, 0],
        [0.196, 0.048],
        [0.17, 0.07],
        [0.111, 0.05],
        [0.067, 0.051],
      ],
      0.151,
      0.018,
      0.004,
    );
    for (const side of [-1, 1]) {
      const blade = [
        [0.08, 0.024],
        [0.117, 0.03],
        [0.182, 0.055],
        [0.201, 0.031],
        [0.208, 0.04],
        [0.19, 0.072],
        [0.115, 0.052],
        [0.083, 0.049],
      ];
      spoke(
        alloy,
        blade.map(([r, u]) => [r, u * side]),
        0.164,
        0.003,
        0.001,
      );
    }
    const hole = t + pi / 6;
    cyl(wheel, dark, point(hole, 0.069, 0.163), 0.017, 0.01, "x", 24);
    ring(wheel, steel, point(hole, 0.069, 0.168), 0.015, 0.0016, "x");
    cyl(wheel, alloy, point(hole, 0.069, 0.17), 0.011, 0.012, "x", 6);
    cyl(wheel, steel, point(hole, 0.069, 0.177), 0.008, 0.002, "x", 12);
  }
  cyl(wheel, trim, point(0.017, 0.186, 0.165), 0.005, 0.028, "x", 12);
  cyl(wheel, steel, point(0.017, 0.186, 0.18), 0.004, 0.006, "x", 12);
  box(brake, steel, [at(0.127), y, z - 0.143], [0.042, 0.135, 0.058], 0.019);
  for (let i = -1; i <= 1; i++)
    box(
      brake,
      cast,
      [at(0.148), y + 0.033 * i, z - 0.143],
      [0.006, 0.012, 0.05],
      0.003,
    );
  for (let i = 0; i < 56; i++) {
    const t = (i * pi) / 28;
    const rib = [
      [0.344, -0.005],
      [0.368, -0.015],
      [0.383, -0.01],
      [0.378, 0.01],
      [0.351, 0.007],
    ];
    panel(
      tire,
      k.rubber,
      rib.map(([r, u]) => polar(t, r, u)),
      "x",
      at(0.121),
      0.014,
      0.001,
    );
  }
}
