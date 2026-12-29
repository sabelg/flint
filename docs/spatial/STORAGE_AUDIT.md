# Flint workstation storage audit and recovery proposal

Date: 25 December 2026. Read-only audit: nothing was deleted, moved, compressed or pruned.
The only write made during this initiative so far is the `flint-spatial` worktree (0.34 GB) and these documents.

## 1. Situation

| Fact | Value |
|---|---|
| Machine | ThinkStation PGX, 20 ARM cores, 121 GB unified memory, NVIDIA GB10 |
| Disks | One internal NVMe, 916 GB ext4, mounted at `/`. No second disk, no external drive attached |
| Used / free | 864 GB used, 4.9 GB free (100%) |
| Measured by `du` (readable as user) | 780 GB |
| Docker (reported by `docker system df`, root-owned) | about 62 GB |
| Not readable without root | about 20 GB (remainder of `/var/lib/docker`, `/root`, system) |

All sizes below come from single `du -x` passes, which count a hard-linked file once.
Git worktrees share one object store (`/home/user/flint/.git`, 1.5 GB); the per-worktree sizes are checkout plus build output, not repeated history.

No large deleted-but-open files were found (only 64 MB in-memory audio buffers), so a reboot would not release meaningful space.

## 2. Inventory by category

| Category | Size | Where |
|---|---|---|
| Model weights and converted checkpoints | 200 GB | `/home/user/flint-models` |
| Flint worktrees (77 directories, excluding models) | about 160 GB | `/home/user/flint`, `/home/user/flint-*` |
| of which build output | 109 GB | `*/build` |
| of which Mojo/MAX environments | 39 GB | `.pixi` in `flint` (16), `flint-v37-max268` (13.6), `flint-tweak-max268` (10) |
| of which checkouts (source + examples) | about 30 GB | 0.33 GB each, plus 6.2 GB of car examples in `flint` |
| of which git history | 1.5 GB | `/home/user/flint/.git` (575 MB packed) |
| Caches | 74 GB | `/home/user/.cache`: flint 25, bazel 20 + 5.5, pip 7.2, rattler 6.5, huggingface 2.4, other 7 |
| Session scratch space | 69 GB | `/tmp/claude-1000` (65 GB in one session folder) |
| Docker | 62 GB | images 48.4, build cache 12.2, stopped containers 1.6 |
| Drone flights and results | 45 GB | `/home/user/DroneFlights` |
| Application data | 27 GB | `/home/user/.local/share`: platform-lab 14, platform backups 6.4, platform 2.7 |
| AutoGenial | 25 GB | `/home/user/AutoGenial` (photographs 14, tmp 5.4) |
| Assistant histories and settings | 33 GB | `.gemini` 11, `.config` 9.5, `.codex` 6.9, `.claude` 5.6 |
| System | about 50 GB | `/usr` 21, swap file 16, `/var` 12 (logs 4.3), `/opt` 3.3 |
| El Hoyo run folder | 12 GB | `/home/user/ElHoyo-20261220` |
| Other projects | about 30 GB | `unimate` 8.3, `gemx-scratch` 6.8, `IDE` 4.8, Blender builds 7, `rollercoaster` 2.3 |
| Capture inbox | 4 GB | `/home/user/FlintCaptureInbox` |

### Verified duplicates (SHA-256)

| Item | Copies | Extra space |
|---|---|---|
| El Hoyo photo set (134 JPG, 2.6 GB) | 7 directories. Inbox original; two flight `images/` folders hard-linked to each other (one physical copy); two `work/images`; `ElHoyo-20261220/qa/.../0f6e42/images`; `ElHoyo-20261220/volume/flight/images` | 10.4 GB in four redundant copies. First file hashed identical in five folders and counts match; the two `ElHoyo-20261220` copies were matched by count and size only |
| `MAX_0004.MP4` (1.5 GB) | `DroneFlights/...400ee6/images` and `ElHoyo-20261220/qa/.../3f3e98/images` | 1.5 GB |
| DINOv2 encoder (1.16 GB) | `flint-models/triposg/...` and `flint-models/hi3d/dino` | 1.2 GB |
| MotionBricks ONNX (723 MB) | checkout, its git-lfs object, and `.cache/flint/motionbricks` | 0.7 GB (cache copy) |
| Rigging GLBs (887 MB) | two identical pairs under `flint-models/_build` and `_ref` | 1.8 GB |

Checked and found **not** duplicates despite equal sizes: the two `ltx-video` `video.safetensors`, `ltx.safetensors` vs `ltx-dev.safetensors`, and the same-size TRELLIS, pixal3d and hi3d checkpoints.

## 3. Classification

**Critical and irreplaceable**
- `/home/user/FlintCaptureInbox/El-Hoyo-Court/photos` (2.6 GB): the only original still set from MARK II.
- `/home/user/DroneFlights/flight-20261220-134151-400ee6/images/MAX_0004.MP4` (1.5 GB): original drone video.
- `/home/user/flint-v37-integration/tools/drone` (12 MB) and `tools/motion_studio`: **untracked in git, exist nowhere else.** This holds the checkpoint-accuracy and survey research.
- Uncommitted work: car models in `/home/user/flint/examples/*_parts` (6.2 GB), `/home/user/flint-forma123-cars` (63 changed paths), `flint-v37-max268` (89), `flint-v37-villa` (73), `flint-py` (37).
- Branches that exist only on this disk: `feature/automotive-reality`, `feature/automotive-ultra-20261223`, `integration/studio-automotive-20261222`. They are not on the GitHub remote.
- `/home/user/AutoGenial/assets/photographs` (14 GB), `/home/user/.local/share/flint-platform` (2.7 GB database and blobs).

**Important and expensive to reproduce**
- El Hoyo survey products: `DroneFlights/...02bf7a/{layers,inspection}` and `work/{odm_dem,odm_orthophoto,odm_georeferencing,odm_texturing*,odm_meshing}` (about 2.5 GB), `ElHoyo-20261220/{survey,gs,verification,volume/ultraGS}`.
- `/home/user/flint/output/alder-pass` (15 GB, git-ignored renders, last read 9 Dec).
- `/home/user/flint-v37-villa/build` (16.5 GB) and `/home/user/flint-v37-integration/build/drone` (17 GB): research outputs inside build folders, including the Wards Hill accuracy results.
- Converted model weights that took compute to produce (for example `ltx-video/text.safetensors`, `.cache/flint/hymotion-lite/qwen.bf16`).
- `/home/user/.local/share/flint-platform-backups` (6.4 GB).

**Reproducible but computationally expensive**
- `DroneFlights/...02bf7a/work/opensfm` (26 GB) and `work/odm_filterpoints` (1.7 GB): dense-matching intermediates of the 56-minute Ultra run.
- `DroneFlights/...631bef/work` (4.2 GB), `...400ee6/work` (3.2 GB).

**Safely regenerable**
- Compiled output in the CI and migration worktrees' `build` folders (47 GB across about 45 worktrees).
- `.cache/bazel` and `.cache/bazel-disk-cache` (25.5 GB), `.cache/pip` (7.2 GB), `.cache/rattler` (6.5 GB).
- Docker build cache (12.2 GB) and untagged intermediate images.
- Upstream model downloads kept beside their converted forms (for example `flint-models/ltx-video/upstream-pinned`, 30 GB).
- Chrome's on-device model (`.config/google-chrome/OptGuideOnDeviceModel`, 4 GB).

**Verified duplicates**: section 2 table, about 15.6 GB.

**Temporary and potentially disposable**
- `/tmp/claude-1000/s/834124103832` (65 GB): scratch space of the session building the Forma123 cars. 40 GB of `.step` and 13.5 GB of `.mesh` intermediates. **It was written to today at 13:57 and that session appears to be still active, so it is in use.**
- `/tmp/claude-1000/s/{105904950446,641380639953}` (2.8 GB, last written 23 Dec).
- `/home/user/AutoGenial/tmp` (5.4 GB, git-ignored).
- System journal (4.0 GB).

**Unknown, needs the owner's decision**
- Docker images `deepsong/dino` and `deepsong/pytorch` / `nvcr.io/nvidia/pytorch` (about 25 GB each, sharing layers; no container uses them) and `flint-sam3d-spark` (15.6 GB).
- Large model sets not read since early December: `devstral-small-2-24b` (14 GB, 6 Dec), `sam-3d-objects` (13 GB, 9 Dec), `ltx-video` (49 GB, 11 Dec), `flux-2-klein-base-9b.safetensors` (17 GB), `hymotion-lite` (17 GB, 8 Dec).
- Assistant session histories (`.codex/sessions` 3.7 GB, `.gemini/antigravity` 9.7 GB, `.claude/projects` 5.5 GB).
- `unimate`, `gemx-scratch`, `IDE`, three Blender trees.

## 4. Recovery proposal (nothing executed)

Tier 1 is low risk: compiled output, download caches, verified duplicates and intermediates whose final products are kept.

| # | Path | Size | Purpose | In use | Regenerable | Duplicate/backup | Risk | Proposed action | Recoverable |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `~/.cache/bazel`, `~/.cache/bazel-disk-cache` | 25.5 GB | Build cache | Last read 16 Dec | Yes, by rebuilding | n/a | Low; next Bazel build is slow | Delete | 25.5 GB |
| 2 | `~/.cache/pip`, `~/.cache/rattler` | 13.7 GB | Package download caches | No (environments are real copies, only 5 to 10 files hard-linked) | Yes, by download | n/a | Low | Delete | 13.7 GB |
| 3 | Docker build cache | 12.2 GB | Image build layers | No | Yes | n/a | Low | `docker builder prune` | 12.2 GB |
| 4 | Docker untagged images and the three stopped containers | 6.4 GB | Leftovers | No | Yes | n/a | Low; confirm `flint-supra-chair` holds nothing wanted | Remove individually by id | 6.4 GB |
| 5 | Compiled output in CI/migration worktree `build` folders | 47 GB | Test and gate binaries | Two worktrees have running services (`flint-pr11-boundary-ci`, `flint-migration-v37-206a8d62-ci`) and are excluded | Yes, by rebuilding | n/a | Medium-low: some `build` folders also hold hand-written scripts (`build/port/...`, `build/upgrade/...`). Delete only compiled subfolders (`v5`, `studio-tests*`) after listing each | Delete compiled subfolders only | about 35 GB |
| 6 | `DroneFlights/...02bf7a/work/opensfm/undistorted` and `work/odm_filterpoints` | 26.7 GB | Dense-matching intermediates of the Ultra run | No | Yes, 56 minutes of compute | Final DTM, orthophoto, mesh and layers are kept | Low-medium: the full 65-million-point cloud would need a re-run | Delete after confirming the exported point cloud opens | 26.7 GB |
| 7 | Redundant El Hoyo photo copies (two `work/images`, `ElHoyo-20261220/qa/.../0f6e42/images`, `ElHoyo-20261220/volume/flight/images`) and the second `MAX_0004.MP4` | 11.9 GB | Working copies | No | Yes | Originals in the inbox and flight folders | Low once every file is checksum-matched | Full per-file checksum, then delete | 11.9 GB |
| 8 | `flint-v37-integration/build/drone/browser/r19/wards.7z` | 9.4 GB | Archive of the public Wards Hill photos | No | Yes, public download | Extracted photos are beside it | Low after confirming all 500 extracted photos are present | Delete the archive | 9.4 GB |
| 9 | `.config/google-chrome/OptGuideOnDeviceModel` | 4.0 GB | Chrome on-device model | Chrome-managed | Yes, Chrome re-downloads if needed | n/a | Low | Delete | 4.0 GB |
| 10 | System journal | 4.0 GB | Logs | Yes | No | n/a | Low | Trim to 500 MB (needs sudo, which I do not have) | 3.5 GB |
| 11 | Old session scratch (`105904950446`, `641380639953`) | 2.8 GB | Scratch from 23 Dec | No | Unknown | n/a | Low | Delete | 2.8 GB |
| 12 | Duplicate model files (section 2) | 3.7 GB | Same bytes twice | Yes | n/a | Each has a verified twin | Low | Replace the copy with a hard link | 3.7 GB |
| | **Tier 1 total** | | | | | | | | **about 155 GB** |

Tier 2 needs a decision from you because the data is in use, is someone else's project, or would need re-downloading.

| # | Path | Size | Purpose | In use | Regenerable | Risk | Proposed action | Recoverable |
|---|---|---|---|---|---|---|---|---|
| 13 | `/tmp/claude-1000/s/834124103832` | 65 GB | Car-build session scratch | **Yes, today** | Mostly; exports were copied to `examples/` | High while that session runs. Also, `/tmp` is commonly cleared at reboot | Wait until that session ends, confirm exports, then delete | 65 GB |
| 14 | `flint-models/ltx-video/upstream-pinned` | 30 GB | Original downloads beside converted weights | Last read 11 Dec | Yes, by download | Low | Delete, or move to external | 30 GB |
| 15 | `deepsong/*` and `nvcr.io/nvidia/pytorch` Docker images | about 25 to 30 GB | Deepsong project images | No container uses them | Yes, by pull/rebuild | Depends on Deepsong | Your call | about 25 GB |
| 16 | `flint-tweak-max268/.pixi`, `flint-v37-max268/.pixi` | 23.6 GB | Toolchain copies for the two upgrade worktrees | Only when building there | Yes, `pixi install` | Medium: those worktrees cannot build until reinstalled | Delete if the upgrade work is paused | 23.6 GB |
| 17 | Cold model sets: `devstral-small-2-24b`, `sam-3d-objects`, `flux-2-klein-base-9b.safetensors`, `.cache/flint/hymotion-lite`, rest of `ltx-video` | about 80 GB | Generative models not used by reconstruction | Not read since 6 to 11 Dec | Downloads yes; converted files need compute | Medium | Move to an external drive rather than delete | about 80 GB |
| 18 | `flint/output/alder-pass` | 15 GB | Published gallery renders | Last read 9 Dec | Expensive | Medium | Move to external archive | 15 GB |
| 19 | `flint-sam3d-spark` image | 15.6 GB | SAM-3D container | Stopped container depends on it | Rebuild | Medium | Your call | 15.6 GB |
| | **Tier 2 total** | | | | | | | **about 255 GB** |

### Can we recover 200 GB or 300 GB?

- **About 155 GB** is recoverable from Tier 1 alone with no loss of original data or research.
- **200 GB or more** is reached by adding row 13 once the car session has finished (about 220 GB), or rows 14 and 16.
- **300 GB or more** is only reachable by also moving the cold model weights and archives off this disk (rows 17 and 18). There is no second disk in the machine today, so this needs an external drive; I do not recommend deleting converted weights to hit the number.

### Risks that are more urgent than space

1. **No off-machine copy of key work.** Three reconstruction branches are not on the remote, `tools/drone` is untracked, and the car models are uncommitted. One NVMe at 100% holds all of it.
2. **A full disk is itself a hazard**: the platform database, the daily backup job and any running build can fail or corrupt on a failed write.
3. The 65 GB scratch folder sits in `/tmp`.

## 5. Long-term storage architecture

One root per class, each a configurable path so any of them can sit on another disk:

| Root (env var) | Contents | Rule |
|---|---|---|
| `FLINT_SRC` | Git checkouts | Internal disk. Build output goes to `FLINT_SCRATCH`, not inside worktrees |
| `FLINT_CAPTURES` | Original photos, video, logs, per-session manifest with SHA-256 per file | Write-once, read-only after ingest. Never auto-deleted. Two copies minimum |
| `FLINT_MODELS` | Weights, one shared store | Content-addressed; each tool links to it instead of holding a copy |
| `FLINT_SCRATCH` | Job working folders, dense intermediates, compile output | Disposable by definition. Size-capped, cleared when a job is accepted |
| `FLINT_PROJECTS` | Active projects: database, component products, versions | Internal disk, backed up nightly |
| `FLINT_PUBLISHED` | Streamable viewer assets | Regenerable from projects; can live on a web host |
| `FLINT_ARCHIVE` | Finished experiments, old runs | External or cold storage with a checksum manifest |
| `FLINT_BACKUP` | Copies of captures, projects and git bundles | Different physical device |

Design points:

- **Content-addressed store.** The platform already stores uploads as SHA-256 blobs (`tools/platform/store.py`), and the Studio bridge already uploads in checksummed 8 MiB chunks and de-duplicates folder imports by hash. Extending the same blob store to capture sets and job inputs means a photo is stored once, and jobs reference it by hash or hard link. That alone would have avoided the seven El Hoyo copies.
- **Jobs read originals in place.** ODX is currently handed a copied `work/images`; a read-only bind mount or hard links removes that copy.
- **Scratch is separate from results.** A job declares which outputs are products; everything else lives in `FLINT_SCRATCH` and is removed when the job is accepted. On the Ultra run this is the difference between 35 GB and about 3 GB kept.
- **External storage without engine changes.** Tools resolve paths only through these roots (the platform already uses `FLINT_DATA`), so moving captures or models to another disk is a configuration change.
- **Shared model cache.** Point Hugging Face, PyTorch hub and the Flint tools at `FLINT_MODELS`; keep either the upstream download or the converted form, not both, once the conversion is verified.
- **Retention.** Originals never expire automatically. Scratch expires on job acceptance. Superseded reconstruction versions are kept until a per-project policy says otherwise.

### Sizing estimates

Based on the one real measurement available (El Hoyo: 134 photos of 21 MB, 0.4 ha, 2.6 GB originals, 32 GB peak working space at Ultra, about 3 GB of products) and scaled by photo count. Treat these as planning figures, not measurements.

| Project | Photos | Originals (JPG) | Peak scratch (Ultra / Standard) | Kept products |
|---|---|---|---|---|
| Small lot, under 1 ha | 150 to 400 | 3 to 8 GB | 35 to 90 GB / 8 to 20 GB | 3 to 8 GB |
| House, exterior and interior | 600 to 1,500 (drone + phone) | 8 to 20 GB | 60 to 150 GB / 15 to 40 GB | 5 to 15 GB |
| Agricultural sector, 5 to 10 ha | 800 to 2,000 | 17 to 42 GB | split into tiles; 100 to 200 GB at a time | 15 to 40 GB |
| Large farm, 50 ha at 2 to 3 cm GSD | 3,000 to 6,000 | 60 to 130 GB | must be tiled; 150 to 250 GB at a time | 60 to 150 GB |

Shooting DNG as well roughly triples the originals. Practical conclusion: the internal disk should hold source, models in use and one active project; captures, archive and backup belong on external storage. A pair of 2 to 4 TB external SSDs (one for captures and archive, one for backup) is the one purchase that would materially help; it is not required to start.

## 6. Working-space gate for reconstruction

No reconstruction will be launched until free space is verified against the profile:
Preview on El Hoyo needs about 5 GB, Ultra about 35 GB. With 4.9 GB free today, nothing beyond unit tests is safe to run.
