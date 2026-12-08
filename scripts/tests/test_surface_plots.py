# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""The 3D car-surface plots frame the car, not the points that no face uses.

Every ShapeNetCar ``quadpress_smpl.vtk`` holds 96 points that no quad uses,
and they sit in a box about twice the size of the car. ``load_surface_mesh``
keeps them (the pressure arrays are in file order), so the plots must take
their axis limits from the points the faces use.
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))


def _car_with_unused_box() -> tuple[np.ndarray, np.ndarray]:
    """A unit cube of 6 quads (the car) and 8 unused points at +-5."""
    corners = np.array(
        [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
    )
    box = 5.0 * (2.0 * corners - 1.0)
    points = np.concatenate([box, corners])  # unused points first, as in the files
    q = np.array(
        [
            [0, 1, 3, 2],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 3, 7, 5],
        ]
    )
    return points, q + len(box)


def _assert_frames_unit_cube(ax) -> None:
    for lo, hi in (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()):
        assert lo > -0.5 and hi < 1.5, (lo, hi)


def test_used_points_drops_unused_and_renumbers_faces() -> None:
    from scripts.benchmarks._plot_utils import used_points

    points, quads = _car_with_unused_box()
    pts, faces = used_points(points, quads)
    assert len(pts) == 8
    np.testing.assert_array_equal(pts[faces], points[quads])


def test_used_points_is_the_identity_when_every_point_is_used() -> None:
    from scripts.benchmarks._plot_utils import used_points

    points, quads = _car_with_unused_box()
    pts, faces = used_points(points[8:], quads - 8)
    np.testing.assert_array_equal(pts, points[8:])
    np.testing.assert_array_equal(faces, quads - 8)


def test_figure_panel_frames_the_used_points() -> None:
    """make_figures.py / make_landing.py: one surface panel."""
    import matplotlib.pyplot as plt

    from scripts.benchmarks.make_landing import _draw

    points, quads = _car_with_unused_box()
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    c = {"kind": "surface", "v0": points, "t0": tris}
    values = np.arange(len(points), dtype=float)
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    _draw(ax, c, 0, values, "viridis", 0.0, float(values.max()))
    _assert_frames_unit_cube(ax)
    plt.close(fig)


def test_infer_contour_frames_the_used_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """shapenetcar/infer.py: plot_car_surface_pressure."""
    import matplotlib.pyplot as plt

    import scirex.data.datasets.shapenet_car_drag as scd
    from scripts.benchmarks import _plot_utils

    points, quads = _car_with_unused_box()
    monkeypatch.setattr(scd, "load_surface_mesh", lambda _: (points, quads))
    figs = []
    monkeypatch.setattr(plt, "close", figs.append)  # keep the figure to inspect it
    values = np.arange(len(points), dtype=float)
    _plot_utils.plot_car_surface_pressure(
        tmp_path / "quadpress_smpl.vtk", values, values, tmp_path / "contour.png"
    )
    axes3d = [ax for ax in figs[0].axes if ax.name == "3d"]
    assert len(axes3d) == 3
    for ax in axes3d:
        _assert_frames_unit_cube(ax)
    monkeypatch.undo()
    plt.close(figs[0])
