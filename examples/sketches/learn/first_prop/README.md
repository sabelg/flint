# Your first gallery prop

From the Flint repository root, run `pixi install`. The example includes a Blender-authored winch drum. Export your replacement as binary glTF to `examples/sketches/learn/first_prop/prop.glb` with metre units and its origin at the prop. Adjust the camera target in `main.mojo` for taller objects.

Run `bash examples/sketches/learn/first_prop/publish.sh`. Open `build/first-prop/index.html`, drag to orbit, and move the **Prop opacity** slider. The HTML includes the model and the program.

To publish it to a web server where you have SSH write access, run the same command with the destination, for example `bash examples/sketches/learn/first_prop/publish.sh you@your-host:/var/www/html/winch.html`. Open that server’s HTTPS link on your phone. You can also upload the generated HTML to a static host.
