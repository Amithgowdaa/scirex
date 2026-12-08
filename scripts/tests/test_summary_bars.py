# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""The summary bars show the experimental GIWO where it has a page.

``make_figures.py summary`` takes its models from the matrix pages, which
leave GIWO out. ``comparison.md`` says the ShapeNetCar and Car-CFD bars show
GIWO, so the summary adds it for every problem with an experimental page.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from scripts.benchmarks.make_figures import render_summary, summary_models  # noqa: E402

MODELS = ("fno", "wno", "gino", "transolver")


def test_giwo_goes_after_gino_when_it_has_a_page(tmp_path: Path) -> None:
    (tmp_path / "shapenetcar_giwo.md").write_text("# GIWO\n")
    assert summary_models("shapenetcar", MODELS, tmp_path) == (
        "fno",
        "wno",
        "gino",
        "giwo",
        "transolver",
    )


def test_no_giwo_without_a_page(tmp_path: Path) -> None:
    assert summary_models("pipe", MODELS, tmp_path) == MODELS


@pytest.mark.parametrize("problem", ["shapenetcar", "car_cfd"])
def test_summary_bars_of_the_car_problems_show_giwo(
    problem: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """GINO, GIWO and Transolver: 3 bars each, from the committed metrics."""
    render_summary(tmp_path)
    lines = [
        line for line in capsys.readouterr().out.splitlines() if f" {problem}:" in line
    ]
    assert lines == [f"[figures] {problem}: summary bars (3 accuracy, 3 cost)"]
