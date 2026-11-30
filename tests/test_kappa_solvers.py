"""Unit tests for WignerRTAKappaSolver."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from phono3py.conductivity.build_components import KappaSettings
from phono3py.conductivity.grid_point_data import GridPointAggregates
from wte.kappa_solvers import WignerRTAKappaSolver


def _make_dummy_context(num_gp: int = 1) -> KappaSettings:
    """Create a minimal KappaSettings for unit tests."""
    bz_grid = MagicMock()
    return KappaSettings(
        grid_points=np.zeros(num_gp, dtype="int64"),
        grid_weights=np.ones(num_gp, dtype="int64"),
        bz_grid=bz_grid,
        mesh_numbers=np.array([1, 1, 1], dtype="int64"),
        is_kappa_star=False,
        temperatures=np.array([300.0], dtype="double"),
        sigmas=[None],
        boundary_mfp=None,
        band_indices=np.arange(6, dtype="int64"),
        cutoff_frequency=0.0,
        conversion_factor=1.0,
        gv_delta_q=None,
        is_reducible_collision_matrix=False,
    )


def _make_aggregates(
    num_gp: int = 1,
    nat3: int = 6,
    num_sigma: int = 1,
    num_temp: int = 1,
) -> GridPointAggregates:
    """Create a GridPointAggregates with minimal valid data.

    Parameters
    ----------
    num_gp : int
        Number of grid points.
    nat3 : int
        Number of bands (num_band0 == num_band for Wigner).
    num_sigma : int
        Number of broadening widths.
    num_temp : int
        Number of temperatures.

    """
    return GridPointAggregates(
        group_velocities=np.zeros((num_gp, nat3, 3), dtype="double"),
        mode_heat_capacities=np.ones((num_temp, num_gp, nat3), dtype="double"),
        gv_by_gv=np.zeros((num_gp, nat3, 6), dtype="double"),
        gamma=np.ones((num_sigma, num_temp, num_gp, nat3), dtype="double") * 0.1,
        vm_by_vm=np.zeros((num_gp, nat3, nat3, 6), dtype="complex128"),
    )


@pytest.mark.parametrize("computed", [True, False])
def test_get_extra_grid_point_output_velocity_operator(computed: bool):
    """The velocity solver's velocity operators go to the grid-point output (None
    before it ran).
    """
    num_gp, nat3 = 2, 6
    velocity_operators = (
        np.random.default_rng(42).random((num_gp, nat3, nat3, 3)).astype("complex128")
        if computed
        else None
    )
    acc = WignerRTAKappaSolver(
        kappa_settings=_make_dummy_context(num_gp=num_gp),
        frequencies=np.ones((1, nat3), dtype="double"),
        volume=1.0,
        velocity_solver=SimpleNamespace(velocity_operators=velocity_operators),
    )
    acc.finalize(_make_aggregates(num_gp=num_gp, nat3=nat3))

    extra = acc.get_extra_grid_point_output()
    assert extra["velocity_operator"] is velocity_operators
    assert acc.get_extra_kappa_output()["velocity_operator"] is velocity_operators
