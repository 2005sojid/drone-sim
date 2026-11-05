"""Local replacement for CI: lint, format check, tests and smoke runs.

    python scripts/check.py          # everything (about 3 minutes)
    python scripts/check.py --quick  # lint + format only

The git pre-push hook in .githooks runs this, so nothing broken reaches GitHub.
Enable it once per clone:  git config core.hooksPath .githooks
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(title: str, *cmd: str) -> bool:
    print(f"--- {title}: {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    env = os.environ | {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}
    ok = subprocess.run(cmd, cwd=ROOT, env=env).returncode == 0
    print(f"--- {title}: {'ok' if ok else 'FAILED'} ({time.perf_counter() - t0:.0f} s)\n")
    return ok


def main() -> int:
    py = sys.executable
    steps = [
        ("lint", py, "-m", "ruff", "check", "src", "tests", "scripts"),
        ("format", py, "-m", "ruff", "format", "--check", "src", "tests", "scripts"),
    ]
    if "--quick" not in sys.argv:
        steps += [
            ("tests", py, "-m", "pytest", "-q"),
            ("calculator", py, "-m", "drone_sim", "info"),
            ("landing", py, "-m", "drone_sim", "land", "esp32_mini", "--headless", "--runs", "1"),
            (
                "constructor",
                py,
                "-m",
                "drone_sim",
                "build",
                "local_a2212_3s",
                "--samples",
                "8",
                "--out",
                str(Path(tempfile.gettempdir()) / "drone_sim_check_build.yaml"),
                "--force",  # a scratch file: always replace it
            ),
        ]
    failed = [s[0] for s in steps if not run(*s)]
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
