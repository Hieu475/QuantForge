"""Every QUANTFORGE_* variable the package mentions is listed in ENVIRONMENT.md."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_every_variable_is_documented():
    used = set()
    for p in (ROOT / "python" / "quantforge").rglob("*"):
        if p.suffix in (".py", ".cpp", ".cu", ".cuh", ".c"):
            used |= set(re.findall(r"QUANTFORGE_[A-Z0-9_]*[A-Z0-9]", p.read_text(errors="replace")))
    listed = set(re.findall(r"`(QUANTFORGE_[A-Z0-9_]+)`", (ROOT / "ENVIRONMENT.md").read_text()))
    assert sorted(used - listed) == []
