#!/usr/bin/env python3
"""Markdown Scoreboard Generator for Flint v36 Zero-Cheat 3-Track GPU Fair-Fight Suite.

Supports:
- Track B head-to-head JSON (`--track-b <json>`)
- Optional Baseline vs Candidate Track B comparison (`--baseline-b <json> --track-b <json>`)
- Optional Track C Native Vulkan 1.3 vs Three.js r187 JSON (`--track-c <json>`)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _fmt(val: Optional[float], digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}{suffix}"


def _fmt_ratio(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    return f"**{val:.2f}x**"


def render_track_b_section(
    data: Dict[str, Any],
    baseline: Optional[Dict[str, Any]] = None,
) -> List[str]:
    lines: List[str] = []
    sys_info = data.get("system", {})
    cfg = data.get("config", {})
    adapter = data.get("adapter") or {}

    lines.append("## Track B: Flint WebGPU vs Stock Three.js r187 WebGPURenderer")
    lines.append("")
    lines.append(
        f"- **GPU:** `{sys_info.get('gpuName') or adapter.get('vendor', 'unknown')}` "
        f"(WebGPU adapter vendor: `{adapter.get('vendor', 'unknown')}`)"
    )
    lines.append(f"- **Browser:** `{sys_info.get('chromeVersion', 'unknown')}`")
    lines.append(
        f"- **Flint Build:** `{sys_info.get('flintGitBranch', '?')}@{sys_info.get('flintGitCommit', '?')}`"
    )
    lines.append(
        f"- **Config:** `{cfg.get('width')}x{cfg.get('height')}`, warmup `{cfg.get('warmup')}` frames, "
        f"measure `{cfg.get('frames')}` frames x `{cfg.get('rounds')}` interleaved A/B/C rounds, "
        f"`shadowCache={cfg.get('allowShadowCache')}`"
    )
    lines.append("")

    # Primary GPU Table
    lines.append(
        "| Tier | Tris | Lights | Flint GPU (med / p90 / IQR) | Three.js r187 GPU (med / p90 / IQR) | "
        "Ctrl Noise Floor | Three / Flint | Flint CPU | Three CPU | Visual Check |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    )

    capped_tiers: List[str] = []
    for t in data.get("tiers", []):
        tid = t["tierId"]
        summ = t.get("sceneSummary", {})
        c = t.get("comparison", {})
        flint = t["arms"]["flint"]
        three = t["arms"]["three-stock"]
        vis = t.get("visualParity") or {}

        total_tris = summ.get("totalTriangles", 0)
        tris_str = (
            f"{total_tris / 1_000_000.0:.2f}M"
            if total_tris >= 1_000_000
            else f"{total_tris / 1000.0:.0f}k"
        )
        req_l = c.get("requestedLights", summ.get("requestedLights", 0))
        act_l = c.get("flintActiveLights", req_l)
        if c.get("flintLightsCapped"):
            lights_str = f"{act_l}/{req_l}*"
            capped_tiers.append(f"`{tid}` (Flint active={act_l} vs requested={req_l})")
        else:
            lights_str = str(req_l)

        fg = flint["gpuPassSumMs"]
        tg = three["gpuPassSumMs"]
        flint_gpu_cell = f"{_fmt(fg.get('median'))} / {_fmt(fg.get('p90'))} / {_fmt(fg.get('iqr'))} ms"
        three_gpu_cell = f"{_fmt(tg.get('median'))} / {_fmt(tg.get('p90'))} / {_fmt(tg.get('iqr'))} ms"
        noise_cell = _fmt(c.get("noiseFloorPct"), 1, "%")
        ratio_cell = _fmt_ratio(c.get("speedupThreeOverFlint"))
        if c.get("flintLightsCapped"):
            ratio_cell += "*"
        sig_tag = " (sig)" if c.get("significant") else " (noise)"

        flint_cpu = _fmt(flint["cpuSubmitMs"].get("median"), 3, " ms")
        three_cpu = _fmt(three["cpuSubmitMs"].get("median"), 3, " ms")
        if vis:
            ok_tag = "OK" if vis.get("bothNonBlank") else "FAIL"
            vis_cell = (
                f"{ok_tag} (PSNR {_fmt(vis.get('psnrDb'), 1, 'dB')}, "
                f"luma {_fmt(vis.get('meanLumaFlint'), 2)}/{_fmt(vis.get('meanLumaThree'), 2)})"
            )
        else:
            vis_cell = "n/a"

        lines.append(
            f"| `{tid}` | {tris_str} | {lights_str} | {flint_gpu_cell} | {three_gpu_cell} | "
            f"{noise_cell} | {ratio_cell}{sig_tag} | {flint_cpu} | {three_cpu} | {vis_cell} |"
        )

    lines.append("")
    if capped_tiers:
        lines.append(
            "> **Audit Note (`*`):** Flint capped punctual lights on: "
            + ", ".join(capped_tiers)
            + ". Compare uncapped tiers for strict lighting parity until `maxLights` >= 128."
        )
        lines.append("")

    # Per-pass breakdown for Flint
    lines.append("### Flint Per-Pass Hardware Timestamp Breakdown (Median ms)")
    lines.append("")
    lines.append("| Tier | GPU Span (end-start) | Pass Sum | Pass Breakdown |")
    lines.append("|---|---:|---:|---|")
    for t in data.get("tiers", []):
        flint = t["arms"]["flint"]
        passes = flint.get("passMediansMs") or {}
        top_passes = sorted(passes.items(), key=lambda kv: kv[1], reverse=True)
        breakdown = ", ".join(f"`{k}` {v:.3f}ms" for k, v in top_passes) if top_passes else "n/a"
        lines.append(
            f"| `{t['tierId']}` | {_fmt(flint['gpuSpanMs'].get('median'), 3, ' ms')} | "
            f"{_fmt(flint['gpuPassSumMs'].get('median'), 3, ' ms')} | {breakdown} |"
        )
    lines.append("")

    # Optional Baseline vs Candidate comparison table
    if baseline is not None:
        base_map = {t["tierId"]: t for t in baseline.get("tiers", [])}
        base_commit = baseline.get("system", {}).get("flintGitCommit", "baseline")
        cand_commit = sys_info.get("flintGitCommit", "candidate")
        lines.append(f"### Flint Evolution: `{base_commit}` Baseline vs `{cand_commit}` Candidate")
        lines.append("")
        lines.append(
            f"| Tier | `{base_commit}` GPU | `{cand_commit}` GPU | Speedup | "
            f"`{base_commit}` CPU | `{cand_commit}` CPU | Three.js r187 GPU |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for t in data.get("tiers", []):
            tid = t["tierId"]
            bt = base_map.get(tid)
            if not bt:
                continue
            b_gpu = bt["arms"]["flint"]["gpuPassSumMs"].get("median")
            c_gpu = t["arms"]["flint"]["gpuPassSumMs"].get("median")
            b_cpu = bt["arms"]["flint"]["cpuSubmitMs"].get("median")
            c_cpu = t["arms"]["flint"]["cpuSubmitMs"].get("median")
            t_gpu = t["arms"]["three-stock"]["gpuPassSumMs"].get("median")
            sp = (b_gpu / c_gpu) if (b_gpu and c_gpu and c_gpu > 0) else None
            lines.append(
                f"| `{tid}` | {_fmt(b_gpu, 3, ' ms')} | {_fmt(c_gpu, 3, ' ms')} | {_fmt_ratio(sp)} | "
                f"{_fmt(b_cpu, 3, ' ms')} | {_fmt(c_cpu, 3, ' ms')} | {_fmt(t_gpu, 3, ' ms')} |"
            )
        lines.append("")

    return lines


def _render_track_c_arm_table(
    title: str,
    scenes: List[Dict[str, Any]],
    native_key: str,
    speedup_key: str,
    vis_key: str,
) -> List[str]:
    lines: List[str] = []
    lines.append(f"### {title}")
    lines.append("")
    lines.append(
        "| Scene | Tris | Flint Native Vulkan GPU (med / p95) | Flint Period / CPU | "
        "Flint Startup (load+upload) | Flint VRAM | Three.js r187 GPU (med) | "
        "Three / Native | Visual Parity (luma / PSNR) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")

    for s in scenes:
        nv = s.get(native_key) or {}
        tw = s.get("threeWebGpu") or {}
        vis = s.get(vis_key) or {}
        tris = nv.get("drawn_tris") or tw.get("triangleCount") or 0

        if nv:
            nv_cell = f"{_fmt(nv.get('gpu_median_ms'))} / {_fmt(nv.get('gpu_p95_ms'))} ms"
            period_cpu_cell = f"{_fmt(nv.get('period_ms'), 2)} / {_fmt(nv.get('cpu_ms'), 2)} ms"
            load_ms = nv.get("load_ms")
            upload_ms = nv.get("upload_ms")
            if load_ms is not None and upload_ms is not None:
                startup_cell = f"{(load_ms + upload_ms):.0f} ms ({load_ms:.0f}+{upload_ms:.0f})"
            else:
                startup_cell = "n/a"
            vram_cell = _fmt(nv.get("vram_mb"), 1, " MB")
        else:
            nv_cell = "skipped"
            period_cpu_cell = "n/a"
            startup_cell = "n/a"
            vram_cell = "n/a"

        tw_gpu = tw.get("timings", {}).get("gpuPassSumMs", {}).get("median") if tw else None
        tw_cell = _fmt(tw_gpu, 3, " ms") if tw else "skipped"
        sp_cell = _fmt_ratio(s.get(speedup_key))

        if vis:
            ok_tag = "OK" if vis.get("bothNonBlank") else "FAIL"
            vis_cell = (
                f"{ok_tag} (luma {_fmt(vis.get('meanLumaNative'), 2)}/{_fmt(vis.get('meanLumaThree'), 2)}, "
                f"PSNR {_fmt(vis.get('psnrDb'), 1, 'dB')})"
            )
        elif nv or tw:
            nl = _fmt(nv.get("mean_luma"), 2) if nv else "n/a"
            tl = _fmt((tw.get("visual") or {}).get("meanLuma"), 2) if tw else "n/a"
            vis_cell = f"luma {nl}/{tl}"
        else:
            vis_cell = "n/a"

        lines.append(
            f"| `{s['scene']}` | {tris:,} | {nv_cell} | {period_cpu_cell} | "
            f"{startup_cell} | {vram_cell} | {tw_cell} | {sp_cell} | {vis_cell} |"
        )
    lines.append("")
    return lines


def render_track_c_section(data: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    cfg = data.get("config", {})
    scenes = data.get("scenes", [])
    lines.append("## Track C: Flint Native Vulkan 1.3 vs Browser Stock Three.js r187 WebGPU")
    lines.append("")
    lines.append(
        f"- **Config:** `{cfg.get('width')}x{cfg.get('height')}`, arm `{cfg.get('arm', 'single')}`, "
        f"preset `{cfg.get('preset')}`, opt `-{cfg.get('optLevel', 'O3')}`, "
        f"warmup `{cfg.get('warmup')}` frames, measure `{cfg.get('frames')}` frames, "
        f"`deferredReadback={cfg.get('deferredReadback', False)}`"
    )
    lines.append("")

    has_matched = any(s.get("nativeVulkanMatched") for s in scenes)
    has_aaa = any(s.get("nativeVulkanAaa") for s in scenes)

    if has_matched:
        lines.extend(
            _render_track_c_arm_table(
                "Track C1: Matched PBR Parity (Native Vulkan 1.3 vs Stock Three.js r187 WebGPU)",
                scenes,
                "nativeVulkanMatched",
                "speedupThreeOverNativeMatched",
                "visualParityMatched",
            )
        )

    if has_aaa:
        aaa_preset = cfg.get("preset", "default")
        lines.extend(
            _render_track_c_arm_table(
                f"Track C2: Full AAA Showcase (`{aaa_preset}` preset, Native Vulkan 1.3 vs Stock Three.js r187)",
                scenes,
                "nativeVulkanAaa",
                "speedupThreeOverNativeAaa",
                "visualParityAaa",
            )
        )

    if not has_matched and not has_aaa:
        lines.extend(
            _render_track_c_arm_table(
                "Track C: Native Vulkan 1.3 vs Stock Three.js r187 WebGPU",
                scenes,
                "nativeVulkan",
                "speedupThreeOverNative",
                "visualParity",
            )
        )

    # Per-pass hardware Vulkan timestamp breakdown
    pass_rows: List[Tuple[str, str, Dict[str, Any]]] = []
    for s in scenes:
        if s.get("nativeVulkanMatched"):
            pass_rows.append((s["scene"], "C1-matched", s["nativeVulkanMatched"]))
        if s.get("nativeVulkanAaa"):
            pass_rows.append((s["scene"], "C2-aaa", s["nativeVulkanAaa"]))
        if not s.get("nativeVulkanMatched") and not s.get("nativeVulkanAaa") and s.get("nativeVulkan"):
            pass_rows.append((s["scene"], "native", s["nativeVulkan"]))

    if pass_rows:
        lines.append("### Track C Per-Pass Hardware Vulkan Timestamp Breakdown (Median ms)")
        lines.append("")
        lines.append("| Scene | Arm | GPU Median | Top Pass Breakdown |")
        lines.append("|---|---|---:|---|")
        for scene_name, arm_label, nv in pass_rows:
            passes = nv.get("passes_ms") or {}
            top_passes = sorted(passes.items(), key=lambda kv: kv[1], reverse=True)[:8]
            breakdown = ", ".join(f"`{k}` {v:.3f}ms" for k, v in top_passes) if top_passes else "n/a"
            lines.append(
                f"| `{scene_name}` | `{arm_label}` | {_fmt(nv.get('gpu_median_ms'), 3, ' ms')} | {breakdown} |"
            )
        lines.append("")

    return lines


def parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate Markdown GPU Fair-Fight Scoreboard")
    ap.add_argument("--track-b", type=Path, default=None, help="Track B JSON report")
    ap.add_argument("--baseline-b", type=Path, default=None, help="Optional baseline Track B JSON for delta table")
    ap.add_argument("--track-c", type=Path, default=None, help="Optional Track C JSON report")
    ap.add_argument("--title", default="Flint Engine v5 — Zero-Cheat GPU Fair-Fight Scoreboard")
    ap.add_argument("--out", type=Path, default=None, help="Write Markdown report to file (default: stdout)")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not args.track_b and not args.track_c:
        raise SystemExit("Provide at least one of --track-b or --track-c")

    lines = [f"# {args.title}", ""]
    if args.track_b:
        track_b = json.loads(args.track_b.read_text(encoding="utf-8"))
        baseline_b = (
            json.loads(args.baseline_b.read_text(encoding="utf-8"))
            if args.baseline_b
            else None
        )
        lines.extend(render_track_b_section(track_b, baseline_b))
    if args.track_c:
        track_c = json.loads(args.track_c.read_text(encoding="utf-8"))
        lines.extend(render_track_c_section(track_c))

    md = "\n".join(lines).rstrip() + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"Wrote Markdown scoreboard: {args.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
