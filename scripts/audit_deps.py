"""Audit every locked dependency for known vulnerabilities, PyTorch included.

`pip-audit` on the installed environment skips PyTorch, because builds from PyTorch's own
index carry a local version label (2.14.1+cu130, 2.14.1+cpu) that isn't on PyPI. This exports
the lockfile, strips those labels so each build is checked as its public release, and audits
the full pinned list.

    uv run python scripts/audit_deps.py

Advisories in IGNORED don't fail the audit. Each needs a reason and a condition for removal.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

IGNORED = {
    # pillow 13.0.0: a crafted image can crash ImageMath (CVE-2026-137940). No fixed release
    # exists. Only matplotlib in the eval group needs pillow, so it isn't in the image, and
    # nothing here uses ImageMath. Remove this once a fix ships.
    "GHSA-rr9w-vmjp-9cg9",
}


def main() -> int:
    exported = subprocess.run(
        ["uv", "export", "--format", "requirements-txt", "--no-hashes", "--no-emit-project",
         "--all-groups", "--no-header", "--locked"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    pinned = re.sub(r"\+(?:cpu|cu\d+)\b", "", exported)
    with tempfile.TemporaryDirectory() as tmp:
        requirements = Path(tmp) / "requirements.txt"
        requirements.write_text(pinned)
        command = [sys.executable, "-m", "pip_audit", "--disable-pip", "--no-deps"]
        for advisory in sorted(IGNORED):
            command += ["--ignore-vuln", advisory]
        return subprocess.run([*command, "-r", str(requirements)], check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
