# Dust Run

Drive the Coldwater Ridge gravel stage. Cross twelve pairs of flags in sequence to reach the finish. The car accelerates automatically. Steer with A/D or the arrow keys, brake with S or Down, and hold Space to handbrake. Recover with R or the on-screen button to return to the previous control with a three-second penalty. Touch devices have driving controls. Finishing records your best stage time in this browser.

The car has independent wheel heading and travel direction, reduced traction off the road and contact with pines, timber stacks, the timing arch, marshal posts and the waterline. The stage, handling and timing run in Flint and Mojo. The new 16-knot course crosses a timing gantry and timber shelf before descending to a tarn and returning through two switchbacks. Steering, checkpoint placement and the inset map sample the same spline.

The [rally hatchback](assets/rally.blend) includes the Sawtooth Motor Club livery, scoop, rear wiper and lamps. The editable [Sawtooth Pass landscape](assets/sawtooth-pass.blend) contains the pine stands, three alpine ridges, hewn timber, painted marshal flags and wildflower verges. The [Coldwater Ridge Blender stage](assets/coldwater-stage.blend) contains the crowned and rutted dolomite road, meadow mesh, tarn, reflector posts, apex signs, start truss, and painted dawn cyclorama. The Blender files pack their textures. The firs use three intersecting alpha-cut cards per tree to keep the stage light on phones. The stage takes inspiration from [Trigger Rally Online Edition](https://github.com/CodeArtemis/TriggerRally). All course geometry and vehicle art are authored for Flint.

From the repository root:

```sh
bash tools/flint.sh sketch examples/sketches/dust_run/main.mojo --release --web --out build/art-gallery/dust-run.html
node examples/sketches/ion_ribbon/test_time_trials.mjs build/art-gallery
```

The test expects both games' exported HTML files in the supplied directory.
