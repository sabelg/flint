---
name: flint-figure
description: Model an original rigged character in code from short tables of cross-sections, hair strands, clothing shells and joints, checking it from every side after each step, then give it faces, simulated hair and cloth, and a filmed entrance, and export an animated GLB with `flint figure`.
---

# Characters from tables (`flint-figure`)

Write the character as a `.flfig` text file, build it, look at it, fix it. No Blender, generated mesh or GPU is involved.

```bash
flint figure build hero.flfig --out build/hero.glb --sheet build/hero.png    # GLB and review sheet
flint figure view  hero.flfig --out build/face.png --yaw 25 --crop 0.8,1     # one close picture
flint figure strip hero.flfig --clip Walk --out build/walk.png --yaw 65      # a clip at six times
flint figure faces hero.flfig --out build/faces.png                          # every expression side by side
flint figure film  hero.flfig --clip Entrance --out build/film.png --frames 12 # a storyboard through the clip's own camera
flint figure check hero.flfig                                                # report only
```

Without the global command, run `python3 tools/flint_cli.py figure ...`. Add `--look anime` for flat tones with ink lines, or `--look clay`. The worked examples are `examples/figure/wren.flfig` (a walk) and `examples/figure/tavi.flfig` (faces, physics, an entrance).

## The loop

Add one step at a time. After each step build the sheet, **open the picture**, and write down what is wrong before changing numbers. A clean report only means the parts are closed and connected. It says nothing about whether the character looks right.

1. **Joints and bare body.** Joints, `Torso`, `Neck`, `Head`, limbs. Use `--look clay` to judge the silhouette without colour. Check height, head size, shoulder width, and that the feet rest on y = 0.
2. **Face.** Sculpt with `bumps`, then add eyes, lids, lashes, brows and mouth. Check front, three-quarter and side. A face that works only from the front has its features at the wrong depth.
3. **Hair.** A `Scalp` body first, so no skin shows between locks, then `hair`. Look at the back and the parting.
4. **Clothes.** `shell` over the body with `over=`, sleeves and trousers as `limb`. Look for skin poking through.
5. **Hands, shoes, props.** Take a close `--crop` view of each hand.
6. **Faces.** Write them as poses of lid, brow and mouth joints and compare them with `faces`.
7. **Clips.** Use `strip` from the side and from the back, and `film` when the clip has `shot` rows. Fix joints that pinch and feet that leave the ground.

Stop when a fresh look at all seven views on the sheet finds nothing you would point out to a colleague.

## Units

Metres and degrees. +Y is up, the figure faces +Z, its left side is +X. Angles around the body start at the front: 0 front, 90 left, 180 back. A number can be a parameter or an expression without spaces, such as `0.12*HEAD`. `#` starts a comment.

## Header lines

| Line | Meaning |
| --- | --- |
| `figure NAME` | Name of the model |
| `param NAME = EXPRESSION` | A number to reuse. `param HEAD = 1.14` with `scale=HEAD` resizes the whole head |
| `color NAME #RRGGBB [rough=] [metal=] [glow=]` | A finish. `glow` makes it emit light |
| `joint NAME PARENT X Y Z [hidden]` | World position. The first has parent `-`. A name ending in `.L` also creates `.R`. A `hidden` joint starts shrunk away until a face or clip gives it `size 1` |
| `collide JOINT JOINT RADIUS` | A capsule that simulated hair and cloth cannot enter |

## Blocks

Each block is a header followed by rows. Square brackets mark optional values.

| Block | Rows | Use |
| --- | --- | --- |
| `body NAME` | `ring Y HALF_WIDTH [FRONT] [BACK] [Z] [SQUARE] [X]` | Anything built from horizontal slices, bottom to top: torso, head, shoes, boxes |
| `limb NAME joints=a,b,c` | `ring S HALF_WIDTH [FRONT] [BACK] [SQUARE]` | Arms, legs, sleeves. `S` counts joints: 0 is `a`, 1 is `b`, 1.5 is halfway to `c` |
| `shell NAME` | `ring` as for `body`, plus `[FOLD]` as an eighth value | Coats, skirts, capes, belts, hoods: a wall with thickness |
| `hair NAME size=X,Y,Z` | `strand ANGLE,HEIGHT,LIFT ...` and `gap` | Locks over a skull of that half size, filled in between neighbouring strands |
| `ball NAME size=X,Y,Z` | `bump`, `paint` | Eyes, ears, buttons |
| `tube NAME` | `point X Y Z RADIUS [FLAT]` | Fingers, straps, brows, scarves, handles |
| `sheet NAME` | `rib AX AY AZ BX BY BZ [BOW]` | Thin cloth or paper between two edges: kites, sails, flags, flat mouth shapes |
| `face NAME` | `turn JOINT RX RY RZ`, `move JOINT X Y Z`, `size JOINT S` | One expression. It is also exported as the clip `Face NAME` |
| `clip NAME SECONDS [smooth]` | See the next table | `smooth` eases through the keys |

Rows inside a clip:

| Row | Meaning |
| --- | --- |
| `key TIME JOINT RX RY RZ` | Turns in degrees about world X, then Y, then Z |
| `move TIME JOINT X Y Z`, `size TIME JOINT S` | Shift from the rest position, and scale |
| `face TIME NAME` | Change expression. The first is at time 0 |
| `wave JOINTS RX,RY,RZ CYCLES [LAG] [BASE]` | A hand-made ripple along a chain, without physics |
| `spring JOINT,JOINT,... [stiff=] [drag=] [gravity=] [radius=] [wind=X,Y,Z]` | Simulates a chain of hair, ribbon or cloth with Flint's spring solver against the `collide` capsules, and keeps the result as keys |
| `aim JOINT TARGET` | Turns and stretches a joint so that what reached the target at rest still does: a kite line, a rope |
| `ground START STOP PART,PART` | Keeps the lowest point of those parts on the ground |
| `plant START STOP PART` | The same, and the part does not slide |
| `shot TIME YAW PITCH HEIGHT SPAN [X] [Z]` | The camera: angles in degrees, what height it looks at, and how many metres fit in the picture. Two shots at one time make a cut |

`SQUARE` is 2 for an ellipse, 2.4 for a ribcage, 5 or more for a box. If `FRONT` and `BACK` are missing they copy the value before them.

Bodies, limbs and balls also take detail rows. The plural forms act on both sides of the face:

- `bump X Y Z RADIUS AMOUNT [DX,DY,DZ]` pushes the surface out, or in when the amount is negative. `RADIUS` may be `X,Y,Z`.
- `paint X Y Z RADIUS COLOR [HARDNESS]` tints it. Hardness 0 is a soft blush, 0.9 a crisp iris.

## Options

| Option | Blocks | Meaning |
| --- | --- | --- |
| `color=` | all | A named colour or `#RRGGBB` |
| `joint=` or `joints=a,b` | all | What moves the part. With several joints, list them bottom to top. The weights blend at each joint |
| `at=JOINT`, `pos=X,Y,Z`, `turn=RX,RY,RZ`, `scale=` | all but `limb` for `at` | Write the part around a joint, then place, turn and size it |
| `mirror` | all | Also build the other side, using the `.R` joints |
| `sides=`, `smooth=` | most | Points around, and steps between rows. Raise both where you use small bumps |
| `cap=` | `body`, `limb`, `tube` | Roundness of the ends. 0 is flat |
| `blend=` | jointed parts | How far a bend spreads, in joints. Default 0.22 |
| `from=`, `to=`, `thick=` | `shell` | Opening angles and wall thickness. `from=20 to=340` leaves the front open |
| `over=BODY gap=` | `shell` | Moves the shell out wherever it would cut into a body written above it |
| `folds=` | `shell` | Number of folds. Each row's `FOLD` is their depth in metres |
| `sway=thigh` | `shell`, `tube` | Below the first joint, follow `thigh.L` and `thigh.R` so that a skirt moves with the legs |
| `fill=`, `width=`, `thick=`, `taper=`, `jitter=`, `steps=` | `hair` | Locks between strands, their size, how much of the end narrows, and variety |
| `closed`, `up=X,Y,Z` | `tube` | Join the ends; which way a flat tube faces |

## What works

- **Head.** Write it with `at=head scale=HEAD`, using at least `sides=140 smooth=10`. For a 0.22 m head the eyes sit near 45% of the height. Bigger eyes, a small nose and a short jaw read as younger.
- **Eyelids.** A skin-coloured ball above the eye looks like a sausage. Use a `body` cap with the same centre as the eye, about 1.4 mm larger, starting just above its middle, and turn it back by about 15 degrees so that its edge arches. Put the lash tube on that edge. A visible upper lid over the top of the iris removes a stare.
- **Mouth.** One soft `bump` for each lip, `paint` for colour, and a thin dark tube for the line, with its ends slightly raised.
- **Hair.** Start every strand near the crown. Keep the same number of points in neighbouring strands. Below the skull's middle, `HEIGHT` goes negative and strands hang straight. A low `taper` gives blunt ends, a high one gives spikes.
- **Coats.** An opening of two or three degrees with a flat `tube` over it reads as a closed button front. Give the hem rows more `FOLD` than the waist.
- **Anime faces.** Give each mouth its own flat `sheet` on its own `hidden` joint, and swap them with `size`. A closed eye is a drawn arc on a hidden joint: hide the lid and the eye while it shows. Colours whose names start with `ink` get no outline.
- **Springs.** Use links of about 0.15 m so that a chain bends without kinks. Low `stiff` with wind streams; raise `stiff` when hair folds against a shoulder. Pick the clip's fast moves with care, because the solver answers them.
- **Entrances.** Hold each strong pose for half a second or longer. Put a cut on the landing, a close shot on the expression, and end on the widest silhouette. Start the resting clip from the last pose.
- **Walks.** `strip` prints `lowest_point` for each time. Subtract those values from the hips' `move` rows until they are near zero. Keep the standing foot flat, with thigh, shin and foot turns adding to zero, until it pushes off.

## Report

`check` and `build` print one JSON line and fail when `ok` is false.

- `problems`: an open or badly joined part, or a part that touches nothing. Contact is tested with bounding boxes, so a small gap can be missed.
- `notes`: shells that were moved outward, joints that move nothing, and a figure that does not stand on y = 0.

## Original work

Design your own character. Do not copy a known character, a brand figure or a real person's likeness, and do not trace another artist's model.

## Limits

Parts are separate closed meshes that overlap, so there is no single welded skin and no texture coordinates. Colour comes from finishes and vertex paint. There are no blend shapes: faces are made of moving joints and swapped mouths. Springs simulate chains, not surfaces, so a skirt or coat does not drape. For fitted garments continue with `flint-char-studio`.
