# SPDX-FileCopyrightText: 2026 ZenteiQ AiTech Innovations Pvt. Ltd.
# SPDX-License-Identifier: LGPL-3.0-only

"""The Car-CFD tutorial fixtures must leave JAX's float64 mode as they found it.

The tutorials turn ``jax_enable_x64`` on when imported. If it stays on, every later
test on the same worker sees float64 as the default dtype, and the tolerances in
``tests/tolerances.py`` tighten to float64 values for float32 results.
"""

import pytest

pytest.importorskip("open3d")

import jax

from tests.docs.carcfd_tutorial_helpers import loaded_tutorial


@pytest.mark.parametrize("name", ["carcfd_gino", "carcfd_giwo", "carcfd_transolver"])
def test_loaded_tutorial_restores_x64(name: str) -> None:
    # Each case starts with x64 off, so a leak from an earlier case cannot hide one
    # here; the original value is restored even if an assert fails.
    x64_original = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", False)
        fixture = loaded_tutorial(name)
        next(fixture)
        assert jax.config.read("jax_enable_x64"), f"{name} no longer enables x64"
        fixture.close()
        assert not jax.config.read("jax_enable_x64"), f"{name} left x64 on"
    finally:
        jax.config.update("jax_enable_x64", x64_original)
