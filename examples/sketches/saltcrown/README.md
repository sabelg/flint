# Crown of Salt

An explorable Flint port inspired by [Emily’s Saltcrown film](https://x.com/IamEmily2050/status/2128527073589473636). Its 55 stilt houses, arcaded palace and 220-unit causeway stand above a shallow salt basin. Moored boats rock with their reflections. The environment uses photographic materials and sky lighting, measured terrain and posed residents. [Asset credits](MATERIALS.md)

Choose a viewpoint to visit the skyline, causeway, cloth market, palace, wharf or salt pans. Drag to orbit and pinch or scroll to zoom. Play tour visits all six stops in 39 seconds. Drag, press Escape or choose Stop tour to take control. With reduced motion enabled, the tour cuts between still compositions.

From a Flint checkout, build the gallery edition with

```sh
FLINT_MOBILE_TEXTURE_CAP=512 bash tools/flint.sh sketch examples/sketches/saltcrown/main.mojo --release --web-hosted --out build/web/crown-of-salt.html
python3 -m http.server 8000 --directory build/web
```

Open `http://localhost:8000/crown-of-salt.html`. The HTML and neighboring `crown-of-salt.assets` directory are deployed together. For an offline single-file edition, use `--web` in place of `--web-hosted`.

Edit architecture in `city.mojo`, boats and cargo in `harbour.mojo`, water in `lagoon.mojo`, and the camera paths in `main.web.html`. The scene build bakes vertex shading around nearby geometry. All finished textures and models ship in the remix archive.
