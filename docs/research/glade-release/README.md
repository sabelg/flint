# Glade release performance check

Use the gallery’s **Phone graphics test** and choose **Release check · creek to mill**, or open `/phone-test.html?run=release`. The route lifts a trail stone, opens the bridge, rings the bell and releases the mill ball. At the mill gate, switch to another app and return. Maroon walks up the overlook ramp after resuming. Every waypoint uses the normal game movement or interaction controls.

Time to first movement starts when the scene begins loading and stops on a rendered frame showing at least five centimetres of player displacement. The return leg uses the visibility change as its starting time. Intervals are measured between completed draws while visible. Each leg reports p95, the count and percentage above 33 ms, render resolution, and any empty or near-black samples. Recovery includes both the first visible canvas sample and the first movement. These measurements include browser scheduling and rendering.

**Use this run as baseline** saves a completed clear run in this browser. Future release checks compare with it when the route, GPU, browser version, viewport and device pixel ratio match. Use the same device, refresh rate, power settings and serving conditions to interpret deltas. The JSON export retains the samples summary and waypoint trace.

## Automated release comparison

Run against the gallery served at the supplied base URL. Each run uses a fresh Chrome profile, a 412 × 740 CSS pixel viewport at device pixel ratio 1, and a one-second background tab switch.

```bash
python3 tests/e2e_creative_3d/common/glade_release_check.py http://127.0.0.1:8000 \
  --hardware --release candidate --output /tmp/glade-candidate.json \
  --baseline docs/research/glade-release/v38-route-gb10.json --require-goal
```

Omit `--baseline` to record a new device baseline. The runner checks actual route completion, foreground/background transitions, movement, graphics samples and the 33 ms p95 budget on both legs when `--require-goal` is supplied. A desktop Chrome tab switch exercises browser visibility and foreground recovery. Mobile OS suspension and graphics drivers need their own measurements.

The checked-in baseline used the v38 Glade export with the release-route measurement hook on a local server. That workstation had an NVIDIA GB10 and Chrome 157. The earlier 60-second Glade walk followed a different path and cannot serve as this route’s baseline.

## Measured results

| Local run | First movement | Route p95 | Route intervals over 33 ms | First image after return | First movement after return | Return p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v38 baseline | 450 ms | 17.3 ms | 1 / 677 | 5 ms | 16 ms | 17.4 ms |
| v40 creator update | 295 ms | 17.3 ms | 0 / 679 | 7 ms | 9 ms | 17.0 ms |
| v41 review fixes | 338 ms | 17.4 ms | 0 / 677 | 5 ms | 14 ms | 17.4 ms |

The creator update recorded 304 additional intervals on the return leg, all within 33 ms. The v41 return leg recorded 312 intervals, all within 33 ms. All three reports include the SHA-256 of the scene HTML and there were zero empty or near-black samples in these runs. The values come from a single warm-server, fresh-profile run per version.
