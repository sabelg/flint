#!/usr/bin/env python3
"""Validate all Flint Engine Agent Skills and `.claude-plugin/marketplace.json`."""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / ".agents" / "skills"
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"


def parse_frontmatter(text: str) -> dict[str, str]:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, flags=re.S)
    if not m:
        return {}
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta


def main() -> int:
    errors: list[str] = []
    if not SKILLS_DIR.is_dir():
        print(f"[FAIL] Missing skills directory: {SKILLS_DIR}")
        return 1

    disk_skills = sorted(p.name for p in SKILLS_DIR.iterdir() if p.is_dir())
    if not disk_skills:
        errors.append("No skill directories found under .agents/skills/")

    for name in disk_skills:
        sk_file = SKILLS_DIR / name / "SKILL.md"
        if not sk_file.is_file():
            errors.append(f"{name}: missing SKILL.md")
            continue
        text = sk_file.read_text(encoding="utf-8")
        meta = parse_frontmatter(text)
        if not meta.get("name"):
            errors.append(f"{name}: missing frontmatter 'name'")
        elif meta["name"] != name:
            errors.append(f"{name}: frontmatter name '{meta['name']}' != directory '{name}'")
        desc = meta.get("description", "")
        if len(desc) < 24:
            errors.append(f"{name}: frontmatter 'description' too short ({len(desc)} chars)")
        if "## " not in text:
            errors.append(f"{name}: SKILL.md should contain structured markdown sections")

    if not MARKETPLACE.is_file():
        errors.append("Missing .claude-plugin/marketplace.json")
    else:
        mp = json.loads(MARKETPLACE.read_text(encoding="utf-8"))
        listed = []
        for plugin in mp.get("plugins", []):
            for rel in plugin.get("skills", []):
                p = ROOT / rel
                if not (p / "SKILL.md").is_file():
                    errors.append(f"marketplace.json references missing skill: {rel}")
                listed.append(p.name)
        missing_in_mp = sorted(set(disk_skills) - set(listed))
        if missing_in_mp:
            errors.append(f"Skills on disk missing from marketplace.json: {missing_in_mp}")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}")
        return 1

    print(f"[PASS] Validated {len(disk_skills)} Flint Agent Skills & marketplace.json (0 errors):")
    for s in disk_skills:
        print(f"  - {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
