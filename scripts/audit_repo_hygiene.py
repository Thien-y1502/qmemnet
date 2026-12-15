"""Fail-closed repository hygiene, secret-leak, and clean-room IP-firewall auditor for QMemNet."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    "build",
    "dist",
    "qmemnet.egg-info",
}

BINARY_SUFFIXES = {".png", ".pdf", ".whl", ".gz", ".zip", ".pyc"}

# Dynamic pattern assembly so this audit file itself contains zero literal forbidden tokens
FORBIDDEN_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    ("ojanvu_secret_token", re.compile("oj_" + r"(?:live|test)_[A-Za-z0-9_\-]{6,}")),
    ("windows_drive_workspace", re.compile(r"[DC]:[/\\](?:AI_WORK|Users)", re.IGNORECASE)),
    ("personal_email_leak", re.compile("phihung" + r"ktsx@", re.IGNORECASE)),
    (
        "proprietary_sibling_ip",
        re.compile(
            r"\b(?:"
            + "|".join(
                [
                    "qs" + "3n",
                    "jordan" + "net",
                    "phihung" + "net",
                    "bilinear_" + "quantum",
                    "qos_" + "drivers",
                    "qosys_" + "private",
                    "Build_HDH_" + "Quantum",
                    "QOS_Ecosystem_" + "Private",
                ]
            )
            + r")\b",
            re.IGNORECASE,
        ),
    ),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_public_tree(root: Path) -> list[str]:
    issues: list[str] = []
    env_secret = (os.environ.get("OJANVU_API_KEY") or "").strip()

    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(p in SKIP_DIRS or p.endswith(".egg-info") for p in rel_parts):
            continue
        if not path.is_file() or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        rel_str = path.relative_to(root).as_posix()

        if env_secret and env_secret in text:
            issues.append(f"{rel_str}: contains live OJANVU_API_KEY from environment!")

        for label, pattern in FORBIDDEN_REGEXES:
            match = pattern.search(text)
            if match:
                issues.append(f"{rel_str}: matched forbidden pattern [{label}] -> {match.group(0)!r}")

    return issues


def verify_sibling_locks_if_present(root: Path) -> dict[str, object]:
    """If executed inside the parent workspace, verify sibling SHA-256 locks remain untouched."""
    parent = root.parent
    sib_dir = parent / ("qs" + "3n") / "benchmarks"
    if not sib_dir.is_dir():
        return {"checked": False, "reason": "standalone_public_checkout"}

    verified_files = 0
    mismatches: list[str] = []
    for lock_file in sorted(sib_dir.glob("VALIDATION_LOCK_*.json")):
        data = json.loads(lock_file.read_text(encoding="utf-8"))
        for key in ("file_hashes", "phase2_file_hashes", "file_hashes_sha256"):
            mapping = data.get(key)
            if isinstance(mapping, dict):
                for rel_p, expected_hash in mapping.items():
                    candidate = parent / ("qs" + "3n") / rel_p
                    if not candidate.is_file():
                        candidate = sib_dir / Path(rel_p).name
                    if candidate.is_file():
                        actual = _sha256_file(candidate)
                        if actual.lower() != str(expected_hash).lower():
                            mismatches.append(f"{candidate.name}: expected {expected_hash}, got {actual}")
                        else:
                            verified_files += 1
    return {
        "checked": True,
        "verified_locked_files": verified_files,
        "mismatches": mismatches,
    }


def main() -> int:
    issues = audit_public_tree(REPO_ROOT)
    lock_report = verify_sibling_locks_if_present(REPO_ROOT)
    if lock_report.get("mismatches"):
        for m in lock_report["mismatches"]:  # type: ignore[union-attr]
            issues.append(f"SIBLING_LOCK_MISMATCH: {m}")

    report = {
        "repo_root": REPO_ROOT.name,
        "hygiene_issues_count": len(issues),
        "hygiene_issues": issues,
        "sibling_lock_audit": lock_report,
        "status": "PASS" if not issues else "FAIL",
    }
    print(json.dumps(report, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    sys.exit(main())
