# Pocket Post

Drive a miniature postal van through a handmade harbour village. Deliver three letters in route order. The coloured boxes on the map correspond to kiosks in the scene. The framed box and floating envelope identify the active stop.

Use WASD, arrow keys or the on-screen direction pad to drive. Press **E** or **Deliver** beside the active mailbox. **Play again** clears the route and tyre prints.

From the Flint root, build the standalone browser game with:

```sh
bash tools/flint.sh sketch examples/sketches/pocket_post/main.mojo --release --web --out build/art-gallery/pocket-post.html
```

The editable Blender scene is `assets/harbour-miniatures.blend`. Its collections contain the postal van, island and painted streets, gabled cottages, tiled roofs and storefronts, orchard and flowers, cast-iron letterboxes, lighthouse, rigged sailboats and jetty. The envelope and chevron tyre impressions have their own meshes. The adjacent GLBs are the runtime assets. Flint Mojo handles movement, collisions, the delivery route and the placement of the moving envelope and prints. The small-scale driving interaction takes inspiration from Bruno Simon's Folio.
