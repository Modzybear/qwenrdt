"""Strict IP isolation and recipe sanity tests for public `Modzybear/qwenrdt`."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_zero_private_ip_terms() -> None:
    forbidden = (
        "import minirsi",
        "from minirsi",
        "minirsi",
        "fly-blt",
        "fly_blt",
        "kenyon",
        "delta-moe",
        "delta_moe",
        "upea",
        "proto-upea",
        "proto_upea",
        "tripartite memory",
        "neural circuit ontology",
        "g-hat",
        "g_hat",
        "graph fibration",
        "platonic sr",
        "clean-room",
        "clean_room",
        "weightspaceprogrammingoverseer",
        "interloopsparsebottleneck",
        "inter_loop_bottleneck",
        "engram",
        "circuit_ontology",
    )
    for fpath in list(REPO_ROOT.rglob("*.py")) + list(REPO_ROOT.rglob("*.md")) + list(REPO_ROOT.rglob("*.toml")):
        if fpath.name == "test_qwenrdt_clean.py" or ".git" in fpath.parts:
            continue
        lower = fpath.read_text(encoding="utf-8").lower()
        for term in forbidden:
            assert term not in lower, f"Private IP term '{term}' leaked into public file {fpath}"


def test_scripts_compile_cleanly() -> None:
    for script in sorted(SCRIPTS_DIR.glob("*.py")):
        py_compile.compile(str(script), doraise=True)


def test_recipe_slice_and_flash_dry_run() -> None:
    from recipe_slice_and_flash import run_synthetic_dry_run

    metrics = run_synthetic_dry_run()
    assert metrics["total_loss"] > 0.0
    assert -1.0 <= metrics["hidden_cos"] <= 1.0
    assert metrics["intermediate_loss"] >= 0.0
