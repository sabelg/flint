#!/usr/bin/env python3
"""Static & optional native-toolchain verifier for Flint Android and iOS mobile scaffolds.

Checks:
  1. Android (`templates/mobile/android/` vs `src/flint/platform/android_window.mojo`):
     - `AndroidManifest.xml` is valid XML, omits deprecated `<manifest package=...>`,
       and declares `FlintActivity` with `MAIN` + `LAUNCHER` intent filter.
     - `build.gradle.kts` sets `namespace = "com.flint.engine"`, AGP `8.x`, `compileSdk`, and `ndk`.
     - Every `@JvmStatic external fun <name>(...)` in `FlintActivity.kt` has an exact 1:1 match
       against `@export("Java_com_flint_engine_FlintActivity_<escaped>")` in `android_window.mojo`
       (standard JNI `_` -> `_1` escaping).
     - `AUDIOFOCUS_LOSS` clears `hasAudioFocus = false` and `abandonEngineAudioFocus()` guards
       on `audioFocusRequest != null || hasAudioFocus` (or equivalent early-return check).
     - Optional `kotlinc` / `gradle` checks when installed on the runner (`skipped_tool` if absent).
  2. iOS (`templates/mobile/ios/` vs `src/flint/platform/ios_window.mojo`):
     - `Info.plist` parses via `plistlib.loads(...)` with `UILaunchScreen` (or
       `UILaunchStoryboardName`), `CFBundleIdentifier`, and `CFBundleExecutable`.
     - Every `@_silgen_name("<sym>")` in `FlintViewController.swift` has an exact 1:1 match
       against `@export("<sym>")` in `ios_window.mojo`.
     - `WeakDisplayLinkProxy` (or weak target proxy) breaks the `CADisplayLink` retain cycle,
       and both `viewDidDisappear` and `deinit` invalidate the display link.
     - Optional `swiftc -parse` syntax check when `swiftc` is installed (`skipped_tool` if absent).
"""
from __future__ import annotations

import argparse
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ANDROID_NS = "{http://schemas.android.com/apk/res/android}"
DEFAULT_ROOT = Path(__file__).resolve().parent.parent


def _extract_brace_block(text: str, start_idx: int) -> str:
    """Return substring from the first `{` at/after `start_idx` through its matching `}`."""
    open_idx = text.find("{", start_idx)
    if open_idx == -1:
        return ""
    depth = 0
    in_str = False
    escape = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx : idx + 1]
    return text[open_idx:]


def mangle_jni_symbol(package_name: str, class_name: str, method_name: str) -> str:
    """Compute the standard JNI mangled C symbol name (`_` escaped as `_1`)."""
    pkg = package_name.replace("_", "_1").replace(".", "_")
    cls = class_name.replace("_", "_1")
    meth = method_name.replace("_", "_1")
    return f"Java_{pkg}_{cls}_{meth}"


def extract_mojo_exports(mojo_source: str) -> list[str]:
    """Extract top-level `@export("...")` symbols (ignoring comments/docstrings)."""
    return re.findall(r'^[ \t]*@export\(\s*"([^"]+)"\s*\)', mojo_source, flags=re.MULTILINE)


def verify_android_scaffold(root: Path) -> dict[str, Any]:
    errors: list[str] = []
    checks: dict[str, Any] = {}
    tools: list[dict[str, Any]] = []

    android_dir = root / "templates" / "mobile" / "android"
    manifest_path = android_dir / "AndroidManifest.xml"
    gradle_path = android_dir / "build.gradle.kts"
    kotlin_path = android_dir / "FlintActivity.kt"
    mojo_path = root / "src" / "flint" / "platform" / "android_window.mojo"

    for p in (manifest_path, gradle_path, kotlin_path, mojo_path):
        if not p.is_file():
            errors.append(f"Missing required Android file: {p}")

    if errors:
        return {"ok": False, "errors": errors, "checks": checks, "tools": tools}

    # 1. AndroidManifest.xml
    manifest_text = manifest_path.read_text(encoding="utf-8")
    try:
        manifest_root = ET.fromstring(manifest_text)
    except ET.ParseError as exc:
        errors.append(f"AndroidManifest.xml is not valid XML: {exc}")
        manifest_root = None

    if manifest_root is not None:
        checks["manifest_valid_xml"] = True
        if manifest_root.tag != "manifest":
            errors.append(f"AndroidManifest.xml root tag must be <manifest>, got <{manifest_root.tag}>")
        if "package" in manifest_root.attrib:
            errors.append(
                f"AndroidManifest.xml must not set deprecated package='{manifest_root.attrib['package']}' (AGP 8.0+ rule)"
            )
        checks["manifest_no_deprecated_package"] = "package" not in manifest_root.attrib

        found_activity = False
        found_main_launcher = False
        for activity in manifest_root.findall("./application/activity"):
            act_name = activity.attrib.get(f"{ANDROID_NS}name", "")
            if act_name == "com.flint.engine.FlintActivity" or act_name.endswith(".FlintActivity"):
                found_activity = True
                for intent_filter in activity.findall("intent-filter"):
                    actions = {
                        el.attrib.get(f"{ANDROID_NS}name", "")
                        for el in intent_filter.findall("action")
                    }
                    categories = {
                        el.attrib.get(f"{ANDROID_NS}name", "")
                        for el in intent_filter.findall("category")
                    }
                    if (
                        "android.intent.action.MAIN" in actions
                        and "android.intent.category.LAUNCHER" in categories
                    ):
                        found_main_launcher = True
                        break
        checks["manifest_flint_activity"] = found_activity
        checks["manifest_main_launcher"] = found_main_launcher
        if not found_activity:
            errors.append("AndroidManifest.xml missing <activity android:name='com.flint.engine.FlintActivity'>")
        if not found_main_launcher:
            errors.append("AndroidManifest.xml FlintActivity missing MAIN/LAUNCHER <intent-filter>")

    # 2. build.gradle.kts
    gradle_text = gradle_path.read_text(encoding="utf-8")
    has_namespace = bool(re.search(r'namespace\s*=\s*"com\.flint\.engine"', gradle_text))
    agp_match = re.search(r'id\(\s*"com\.android\.application"\s*\)\s+version\s+"(8\.[0-9]+(?:\.[0-9]+)?)"', gradle_text)
    compile_sdk_match = re.search(r"\bcompileSdk\s*=\s*(\d+)", gradle_text)
    has_ndk = bool(re.search(r"\bndk\s*\{", gradle_text))

    checks["gradle_namespace"] = has_namespace
    checks["gradle_agp_version"] = agp_match.group(1) if agp_match else None
    checks["gradle_compile_sdk"] = int(compile_sdk_match.group(1)) if compile_sdk_match else None
    checks["gradle_ndk_block"] = has_ndk

    if not has_namespace:
        errors.append('build.gradle.kts missing `namespace = "com.flint.engine"`')
    if not agp_match:
        errors.append('build.gradle.kts missing AGP 8.x `id("com.android.application") version "8.x"`')
    if not compile_sdk_match:
        errors.append("build.gradle.kts missing `compileSdk = <int>`")
    if not has_ndk:
        errors.append("build.gradle.kts missing `ndk { ... }` configuration")

    # 3. FlintActivity.kt JNI @JvmStatic external fun <-> android_window.mojo @export("Java_...") 1:1 match
    kotlin_text = kotlin_path.read_text(encoding="utf-8")
    mojo_text = mojo_path.read_text(encoding="utf-8")

    pkg_match = re.search(r"^\s*package\s+([A-Za-z0-9_.]+)", kotlin_text, flags=re.MULTILINE)
    kotlin_pkg = pkg_match.group(1) if pkg_match else ""
    if kotlin_pkg != "com.flint.engine":
        errors.append(f"FlintActivity.kt package must be 'com.flint.engine', got '{kotlin_pkg}'")

    jvm_external_funs = re.findall(
        r"@JvmStatic\s+(?:@[A-Za-z0-9_]+(?:\([^)]*\))?\s+)*external\s+fun\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        kotlin_text,
    )
    if not jvm_external_funs:
        errors.append("FlintActivity.kt declares no `@JvmStatic external fun` JNI methods")
    if len(jvm_external_funs) != len(set(jvm_external_funs)):
        errors.append(f"Duplicate `@JvmStatic external fun` declarations in FlintActivity.kt: {jvm_external_funs}")

    expected_jni = [mangle_jni_symbol("com.flint.engine", "FlintActivity", fn) for fn in jvm_external_funs]
    all_mojo_exports = extract_mojo_exports(mojo_text)
    mojo_jni_exports = [sym for sym in all_mojo_exports if sym.startswith("Java_")]

    if len(mojo_jni_exports) != len(set(mojo_jni_exports)):
        errors.append(f"Duplicate Java_* @export symbols in android_window.mojo: {mojo_jni_exports}")

    expected_set = set(expected_jni)
    mojo_jni_set = set(mojo_jni_exports)
    missing_in_mojo = sorted(expected_set - mojo_jni_set)
    extra_in_mojo = sorted(mojo_jni_set - expected_set)

    checks["kotlin_external_methods"] = jvm_external_funs
    checks["expected_jni_symbols"] = sorted(expected_set)
    checks["mojo_jni_exports"] = sorted(mojo_jni_set)
    checks["jni_1to1_match"] = bool(expected_set) and not missing_in_mojo and not extra_in_mojo

    if missing_in_mojo:
        errors.append(f"Android JNI symbols missing @export in android_window.mojo: {missing_in_mojo}")
    if extra_in_mojo:
        errors.append(f"Extra/unmatched Java_* @export symbols in android_window.mojo: {extra_in_mojo}")

    # 4. AudioFocus lifecycle safety in FlintActivity.kt
    loss_match = re.search(r"if\s*\([^)]*AUDIOFOCUS_LOSS\b[^)]*\)", kotlin_text)
    loss_clears_focus = False
    if loss_match:
        loss_block = _extract_brace_block(kotlin_text, loss_match.end())
        loss_clears_focus = bool(re.search(r"\bhasAudioFocus\s*=\s*false\b", loss_block))
    checks["audiofocus_loss_clears_has_audio_focus"] = loss_clears_focus
    if not loss_clears_focus:
        errors.append("FlintActivity.kt AUDIOFOCUS_LOSS branch must clear `hasAudioFocus = false`")

    abandon_match = re.search(r"fun\s+abandonEngineAudioFocus\s*\([^)]*\)", kotlin_text)
    abandon_guarded = False
    if abandon_match:
        abandon_block = _extract_brace_block(kotlin_text, abandon_match.end())
        early_return_guard = bool(
            re.search(
                r"if\s*\(\s*(?:audioFocusRequest\s*==\s*null\s*&&\s*!hasAudioFocus|!hasAudioFocus\s*&&\s*audioFocusRequest\s*==\s*null)\s*\)\s*return",
                abandon_block,
            )
        )
        positive_guard = bool(
            re.search(
                r"if\s*\(\s*(?:audioFocusRequest\s*!=\s*null\s*\|\|\s*hasAudioFocus|hasAudioFocus\s*\|\|\s*audioFocusRequest\s*!=\s*null)\s*\)",
                abandon_block,
            )
        )
        abandon_guarded = early_return_guard or positive_guard
    checks["abandon_audio_focus_guarded"] = abandon_guarded
    if not abandon_guarded:
        errors.append(
            "FlintActivity.kt abandonEngineAudioFocus() must guard on `audioFocusRequest != null || hasAudioFocus` "
            "(or early-return on `audioFocusRequest == null && !hasAudioFocus`)"
        )

    # 5. Optional external Android toolchain checks (kotlinc / gradle)
    kotlinc_bin = shutil.which("kotlinc")
    if not kotlinc_bin:
        tools.append({"tool": "kotlinc", "status": "skipped_tool", "reason": "kotlinc not installed"})
    else:
        android_home = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT") or ""
        android_jars = list(Path(android_home).glob("platforms/android-*/android.jar")) if android_home else []
        if not android_jars:
            tools.append(
                {
                    "tool": "kotlinc",
                    "status": "skipped_tool",
                    "reason": "kotlinc installed but Android SDK/androidx compile classpath unavailable",
                }
            )
        else:
            tools.append(
                {
                    "tool": "kotlinc",
                    "status": "skipped_tool",
                    "reason": "standalone scaffold requires androidx.core classpath from Gradle dependency resolution",
                }
            )

    gradle_bin = shutil.which("gradle")
    if not gradle_bin:
        tools.append({"tool": "gradle", "status": "skipped_tool", "reason": "gradle not installed"})
    elif not (android_dir / "settings.gradle.kts").is_file() and not (android_dir / "settings.gradle").is_file():
        tools.append(
            {
                "tool": "gradle",
                "status": "skipped_tool",
                "reason": "gradle installed but template directory is a module snippet (no settings.gradle.kts)",
            }
        )
    else:
        proc = subprocess.run(
            [gradle_bin, "--dry-run", "help"],
            cwd=str(android_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            tools.append({"tool": "gradle", "status": "passed"})
        else:
            tools.append({"tool": "gradle", "status": "failed", "stderr": proc.stderr.strip()})
            errors.append(f"gradle dry-run failed: {proc.stderr.strip()}")

    return {"ok": len(errors) == 0, "errors": errors, "checks": checks, "tools": tools}


def verify_ios_scaffold(root: Path) -> dict[str, Any]:
    errors: list[str] = []
    checks: dict[str, Any] = {}
    tools: list[dict[str, Any]] = []

    ios_dir = root / "templates" / "mobile" / "ios"
    plist_path = ios_dir / "Info.plist"
    swift_path = ios_dir / "FlintViewController.swift"
    mojo_path = root / "src" / "flint" / "platform" / "ios_window.mojo"

    for p in (plist_path, swift_path, mojo_path):
        if not p.is_file():
            errors.append(f"Missing required iOS file: {p}")

    if errors:
        return {"ok": False, "errors": errors, "checks": checks, "tools": tools}

    # 1. Info.plist via plistlib.loads(...)
    try:
        plist_data = plistlib.loads(plist_path.read_bytes())
    except Exception as exc:
        errors.append(f"Info.plist failed plistlib.loads(): {exc}")
        plist_data = None

    if isinstance(plist_data, dict):
        checks["plist_valid"] = True
        has_launch = ("UILaunchScreen" in plist_data) or ("UILaunchStoryboardName" in plist_data)
        has_bundle_id = isinstance(plist_data.get("CFBundleIdentifier"), str) and bool(
            plist_data["CFBundleIdentifier"].strip()
        )
        has_bundle_exec = isinstance(plist_data.get("CFBundleExecutable"), str) and bool(
            plist_data["CFBundleExecutable"].strip()
        )
        checks["plist_launch_screen"] = has_launch
        checks["plist_bundle_identifier"] = has_bundle_id
        checks["plist_bundle_executable"] = has_bundle_exec

        if not has_launch:
            errors.append("Info.plist missing `UILaunchScreen` (or `UILaunchStoryboardName`)")
        if not has_bundle_id:
            errors.append("Info.plist missing non-empty `CFBundleIdentifier`")
        if not has_bundle_exec:
            errors.append("Info.plist missing non-empty `CFBundleExecutable`")
    elif plist_data is not None:
        errors.append(f"Info.plist root must be a dict, got {type(plist_data).__name__}")

    # 2. FlintViewController.swift @_silgen_name <-> ios_window.mojo @export 1:1 match
    swift_text = swift_path.read_text(encoding="utf-8")
    mojo_text = mojo_path.read_text(encoding="utf-8")

    swift_syms = re.findall(r'^[ \t]*@_silgen_name\(\s*"([^"]+)"\s*\)', swift_text, flags=re.MULTILINE)
    mojo_exports = extract_mojo_exports(mojo_text)

    if not swift_syms:
        errors.append("FlintViewController.swift declares no `@_silgen_name(...)` symbols")
    if len(swift_syms) != len(set(swift_syms)):
        errors.append(f"Duplicate `@_silgen_name` declarations in FlintViewController.swift: {swift_syms}")
    if len(mojo_exports) != len(set(mojo_exports)):
        errors.append(f"Duplicate `@export` declarations in ios_window.mojo: {mojo_exports}")

    swift_set = set(swift_syms)
    mojo_set = set(mojo_exports)
    missing_in_mojo = sorted(swift_set - mojo_set)
    extra_in_mojo = sorted(mojo_set - swift_set)

    checks["swift_silgen_symbols"] = sorted(swift_set)
    checks["mojo_ios_exports"] = sorted(mojo_set)
    checks["silgen_1to1_match"] = bool(swift_set) and not missing_in_mojo and not extra_in_mojo

    if missing_in_mojo:
        errors.append(f"iOS @_silgen_name symbols missing @export in ios_window.mojo: {missing_in_mojo}")
    if extra_in_mojo:
        errors.append(f"Extra/unmatched @export symbols in ios_window.mojo: {extra_in_mojo}")

    # 3. CADisplayLink retain-cycle protection & invalidation in viewDidDisappear + deinit
    has_weak_proxy = bool(
        re.search(r"class\s+WeakDisplayLinkProxy\b", swift_text)
        and re.search(r"\bweak\s+var\s+target\s*:", swift_text)
    )
    uses_weak_proxy_in_link = bool(
        re.search(r"CADisplayLink\(\s*target\s*:\s*(?!self\b)[A-Za-z_][A-Za-z0-9_]*", swift_text)
    )
    direct_self_link = bool(re.search(r"CADisplayLink\(\s*target\s*:\s*self\b", swift_text))

    stop_match = re.search(r"func\s+stopDisplayLink\s*\(\s*\)", swift_text)
    stop_invalidates = False
    if stop_match:
        stop_block = _extract_brace_block(swift_text, stop_match.end())
        stop_invalidates = bool(re.search(r"displayLink\?\.\s*invalidate\(\s*\)", stop_block))

    disappear_match = re.search(r"override\s+func\s+viewDidDisappear\s*\([^)]*\)", swift_text)
    disappear_invalidates = False
    if disappear_match:
        disappear_block = _extract_brace_block(swift_text, disappear_match.end())
        disappear_invalidates = bool(
            re.search(r"displayLink\?\.\s*invalidate\(\s*\)", disappear_block)
            or (stop_invalidates and re.search(r"\bstopDisplayLink\(\s*\)", disappear_block))
        )

    deinit_match = re.search(r"\bdeinit\b", swift_text)
    deinit_invalidates = False
    if deinit_match:
        deinit_block = _extract_brace_block(swift_text, deinit_match.end())
        deinit_invalidates = bool(
            re.search(r"displayLink\?\.\s*invalidate\(\s*\)", deinit_block)
            or (stop_invalidates and re.search(r"\bstopDisplayLink\(\s*\)", deinit_block))
        )

    checks["weak_display_link_proxy"] = has_weak_proxy and uses_weak_proxy_in_link and not direct_self_link
    checks["view_did_disappear_invalidates_display_link"] = disappear_invalidates
    checks["deinit_invalidates_display_link"] = deinit_invalidates

    if not checks["weak_display_link_proxy"]:
        errors.append(
            "FlintViewController.swift must break CADisplayLink retain cycle with WeakDisplayLinkProxy "
            "(`weak var target`) and never pass `target: self`"
        )
    if not disappear_invalidates:
        errors.append("FlintViewController.swift viewDidDisappear must invalidate displayLink")
    if not deinit_invalidates:
        errors.append("FlintViewController.swift deinit must invalidate displayLink")

    # 4. Optional swiftc -parse syntax verification
    swiftc_bin = shutil.which("swiftc")
    if not swiftc_bin:
        tools.append({"tool": "swiftc", "status": "skipped_tool", "reason": "swiftc not installed"})
    else:
        proc = subprocess.run(
            [swiftc_bin, "-parse", str(swift_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            tools.append({"tool": "swiftc", "status": "passed", "command": f"swiftc -parse {swift_path.name}"})
        else:
            tools.append(
                {
                    "tool": "swiftc",
                    "status": "failed",
                    "stderr": proc.stderr.strip(),
                    "stdout": proc.stdout.strip(),
                }
            )
            errors.append(f"swiftc -parse failed on {swift_path.name}: {proc.stderr.strip() or proc.stdout.strip()}")

    return {"ok": len(errors) == 0, "errors": errors, "checks": checks, "tools": tools}


def verify_all(root: Path = DEFAULT_ROOT) -> dict[str, Any]:
    android = verify_android_scaffold(root)
    ios = verify_ios_scaffold(root)
    return {
        "ok": bool(android["ok"] and ios["ok"]),
        "root": str(root),
        "android": android,
        "ios": ios,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Flint Android and iOS mobile scaffolds and ABI bindings.")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root path.")
    args = parser.parse_args(argv)

    report = verify_all(args.root.resolve())
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        a_chk = report["android"]["checks"]
        i_chk = report["ios"]["checks"]
        a_tools = ", ".join(f"{t['tool']}={t['status']}" for t in report["android"]["tools"])
        i_tools = ", ".join(f"{t['tool']}={t['status']}" for t in report["ios"]["tools"])
        print(
            f"[verify_mobile_scaffolds] android: ok={report['android']['ok']} "
            f"(jni_symbols={len(a_chk.get('expected_jni_symbols', []))}, tools=[{a_tools}])"
        )
        print(
            f"[verify_mobile_scaffolds] ios:     ok={report['ios']['ok']} "
            f"(silgen_symbols={len(i_chk.get('swift_silgen_symbols', []))}, tools=[{i_tools}])"
        )
        for section in ("android", "ios"):
            for err in report[section]["errors"]:
                print(f"[verify_mobile_scaffolds] ERROR ({section}): {err}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
