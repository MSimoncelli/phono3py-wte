"""Unit tests for VelocityOperatorSolver."""

from __future__ import annotations

import numpy as np
from phonopy.phonon.grid import get_qpoints_from_bz_grid_points

from phono3py import Phono3py
from wte.velocity_operator import VelocityOperator
from wte.velocity_solvers import VelocityOperatorSolver


def test_compute_batches_grid_points(si_pbesol: Phono3py):
    """compute() stacks per-grid-point results and keeps the raw velocity operators."""
    si_pbesol.mesh_numbers = [5, 5, 5]
    si_pbesol.init_phph_interaction()
    pp = si_pbesol.phph_interaction
    solver = VelocityOperatorSolver(pp)
    grid_points = np.array(pp.bz_grid.grg2bzg[[0, 7, 31]], dtype="int64")

    result = solver.compute(grid_points)
    velocity_operators = solver.velocity_operators
    assert velocity_operators is not None
    assert result.group_velocities.shape == (3, 6, 3)
    assert result.vm_by_vm.shape == (3, 6, 6, 6)
    assert velocity_operators.shape == (3, 6, 6, 3)
    reference = VelocityOperator(
        pp.dynamical_matrix,
        symmetry=pp.primitive_symmetry,
        frequency_factor_to_THz=pp.frequency_factor_to_THz,
    )
    for i_gp, grid_point in enumerate(grid_points):
        reference.run([get_qpoints_from_bz_grid_points(grid_point, pp.bz_grid)])
        np.testing.assert_array_equal(
            velocity_operators[i_gp], reference.velocity_operators[0]
        )
        single = solver.compute(grid_points[[i_gp]])
        np.testing.assert_array_equal(single.vm_by_vm[0], result.vm_by_vm[i_gp])

    empty = solver.compute(np.array([], dtype="int64"))
    assert empty.group_velocities.shape == (0, 6, 3)
    assert empty.vm_by_vm.shape == (0, 6, 6, 6)
