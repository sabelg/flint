# Flint Studio Automotive review

## Build 3c1e680c

The current vehicle is a reference model with inferred surfaces. It has no
registered captures for this VIN. The separate Reality layer is empty.
The baseline is 117dcd11. The lab uses identical camera presets on the old
geometry and its white studio. New presets were supplied to that version in
the test browser for the comparison. Lighting, articulation state and UI can
differ. No pixel similarity score is justified.

The [Toyota specification](https://www.toyota.com/content/dam/toyota/brochures/pdf/2024/tacoma_ebrochure.pdf#page=28)
provides the nominal short-bed dimensions. The wheelbase is 131.9 inches.
The [decoder](https://vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValues/3TMLB5JNXRM033080?format=json)
reported the T24A-FTS, 2.4 L, four cylinders, gasoline, Double Cab and 4WD.
It warned about the year and left trim and transmission blank.
The [dealer listing](https://www.vivakia.com/inventory/used-2024-toyota-tacoma-trd-off-road-4wd-4d-double-cab-3tmlb5jnxrm033080/)
supports the year, grade, eight-speed automatic and colors. The VIN does
not establish accessory fit, appearance or condition.

The comparison image is [Clock38030's photograph](https://commons.wikimedia.org/wiki/File:2024_Toyota_Tacoma_TRD_Off-Road.jpg)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), presented
unchanged. It shows a different truck. Twelve manually identified points
give a 19.54 pixel radial RMS fit at 650 × 444. The roof accessory, colors,
lighting and subject differ. The error combines pose, point selection and
model differences. Geometry accuracy cannot be derived from this number.
The room uses [Urban Street 04](https://polyhaven.com/a/urban_street_04)
under [CC0](https://polyhaven.com/license). Three secondary trucks are
display variants. No other photographs were bundled or used for training.

## Results

Chrome, ANGLE OpenGL, WebGL2, NVIDIA GB10, 1440 × 900, private Studio via
the workstation socket. Browser timings for a fresh page gave 2.37 s to
the first drawable frame and 2.82 s to a ready showroom. Selected Automotive
and environment resources accounted for 7,004,737 decoded bytes. Vehicle
attribute buffers used 52,279,632 bytes. The exported GLB is 55,808,392
bytes and reloaded as 301 meshes with 79 named components.

| Preset | Orbit FPS | Frame interval p95 in ms | Chrome GPU process MiB after drag |
|---|---:|---:|---:|
| Performance | 29.6 | 34.4 | 594 |
| High | 26.6 | 33.9 | 686 |
| Ultra | 29.9 | 34.3 | 887 |
| Photographic reference | 27.5 | 65.3 | 1331 |

One sequential orbit per profile, 85 input steps, different end angles.
The display cadence was near 30 FPS. Reference uses adaptive resolution
while moving and reached 2880 × 1800 when settled. The GPU process was
64 MiB before navigation. Its total includes browser overhead. No
MacBook, remote streaming, native RT or WebGPU measurement is implied.

The private walkthrough exercised direct picking, individual and combined
doors, entry, first-person look, movement, seats, Escape, cargo, hood, lift,
lighting, steering and inspection cameras. Additional browser checks covered
touch selection, capture exclusion and layer switching, Edit and GLB
round trip. The lab passed 16 old/current pairs and local photo overlay.
The existing project smoke tests opened all ten prior entries. Walk,
flight, generated content isolation, Survey, editing and reload passed
on the existing court project. These tests do not certify visual fidelity.

## Evidence limits

The reference lab contains 35 indexed component categories. Its catalog
separates one licensed original, 27 editorial renditions with source links,
198 unscreened Canadian catalog entries and eight additional source records.
Publisher material remains excluded from reconstruction. The underside
video was identified by metadata only. A shared model name does not
justify combining photographs into one solve.

The saved Honda sparse test has 750 landmarks and five registered views
in the selected component. The track filter flagged 80 with too few views,
336 with narrow baselines and five with excessive error. The remaining
329 lacked reviewed part labels. No targets were transferred to the Tacoma.
Per-component capture, material calibration and held-out inspection remain
necessary before judging defects or publishing a condition representation.
