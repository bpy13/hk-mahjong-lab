"""Task 36d: experiments/stage/retry_step.ps1 restarts a dying training step."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "stage" / "retry_step.ps1"
POWERSHELL = shutil.which("powershell")

# A fake trainer: fails `fail` times (counted in a file), each time moving state.json's
# iteration on by `advance`; then succeeds.
FAKE = """
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); fail = int(sys.argv[2]); advance = int(sys.argv[3])
n = int(d.joinpath("runs").read_text()) if d.joinpath("runs").exists() else 0
d.joinpath("runs").write_text(str(n + 1))
st = d / "state.json"
it = json.loads(st.read_text())["iteration"] if st.exists() else 0
st.write_text(json.dumps({"iteration": it + advance}))
print("fake run", n)
sys.exit(1 if n < fail else 0)
"""


def run(tmp_path: Path, fail: int, advance: int, max_restarts: int = 5) -> tuple[int, int, str]:
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    log = tmp_path / "log.txt"
    args = ",".join(f"'{x}'" for x in (fake, tmp_path, fail, advance))
    cmd = (
        f"& '{SCRIPT}' -Exe '{sys.executable}' -ArgList @({args}) -Log '{log}' "
        f"-State '{tmp_path / 'state.json'}' -Wait 0 -MaxRestarts {max_restarts}; "
        "exit $LASTEXITCODE"
    )
    r = subprocess.run(
        [POWERSHELL or "powershell", "-NoProfile", "-Command", cmd],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    runs = int((tmp_path / "runs").read_text())
    return r.returncode, runs, log.read_text(encoding="utf-8-sig")


@pytest.mark.skipif(POWERSHELL is None, reason="needs Windows PowerShell")
def test_fails_twice_then_resumes(tmp_path: Path) -> None:
    code, runs, log = run(tmp_path, fail=2, advance=10)
    assert (code, runs) == (0, 3)
    assert log.count("retry_step: ") == 2
    assert "restart 1 of 5" in log and "restart 2 of 5" in log


@pytest.mark.skipif(POWERSHELL is None, reason="needs Windows PowerShell")
def test_same_checkpoint_gives_up_after_two_restarts(tmp_path: Path) -> None:
    # The iteration never moves: run, restart, restart, then give up (3 runs).
    code, runs, log = run(tmp_path, fail=99, advance=0)
    assert (code, runs) == (1, 3)
    assert "giving up" in log and log.count("restart ") == 2


@pytest.mark.skipif(POWERSHELL is None, reason="needs Windows PowerShell")
def test_total_restart_cap(tmp_path: Path) -> None:
    code, runs, log = run(tmp_path, fail=99, advance=10, max_restarts=3)
    assert (code, runs) == (1, 4)
    assert "3 restarts used: giving up" in log
    assert json.loads((tmp_path / "state.json").read_text())["iteration"] == 40
