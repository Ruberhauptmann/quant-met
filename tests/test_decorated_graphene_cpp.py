"""Cross-language regression tests for the generic C++ response kernels."""

from __future__ import annotations

import numpy as np
import pytest  # ty: ignore

import quant_met as qm
from tests import decorated_graphene_reference as reference


def _k_grid(n_k: int) -> tuple[np.ndarray, np.ndarray]:
    coordinates = (np.arange(n_k, dtype=float) + 0.5) / n_k - 0.5
    kx, ky = np.meshgrid(coordinates, coordinates, indexing="ij")
    points = np.column_stack((kx.ravel(), ky.ravel(), np.zeros(n_k * n_k)))
    return points, np.full(n_k * n_k, 1.0 / (n_k * n_k))


def test_cpp_total_superfluid_weight_matches_python() -> None:
    points, weights = _k_grid(3)
    delta = np.array([0.1, 0.2, 0.3], dtype=np.complex128)
    for temperature in (0.1, 0.0):
        cpp = qm.core.superfluid_weight(
            reference.decorated_graphene_hamiltonian,
            points,
            weights,
            delta,
            temperature=temperature,
            q_step=0.005,
        )
        python = reference._python_superfluid_weight(
            reference.decorated_graphene_hamiltonian,
            points,
            weights,
            delta,
            temperature=temperature,
            q_step=0.005,
        )
        np.testing.assert_allclose(cpp.tensor, python.tensor, atol=1e-7, rtol=1e-7)
        assert cpp.grand_potential == pytest.approx(python.grand_potential, abs=1e-7)


def test_cpp_components_match_python_and_sum() -> None:
    points, weights = _k_grid(3)
    delta = np.array([0.1, 0.2, 0.3], dtype=np.complex128)
    for temperature in (0.1, 0.0):
        cpp = qm.core.superfluid_weight_components(
            reference.decorated_graphene_hamiltonian,
            points,
            weights,
            delta,
            temperature=temperature,
        )
        python = reference._python_superfluid_weight_components(
            reference.decorated_graphene_hamiltonian,
            points,
            weights,
            delta,
            temperature=temperature,
        )
        np.testing.assert_allclose(cpp.total, python.total, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(cpp.conventional, python.conventional, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(cpp.geometric, python.geometric, atol=1e-8, rtol=1e-8)
        np.testing.assert_allclose(cpp.conventional + cpp.geometric, cpp.total, atol=1e-10)

    zero = qm.core.superfluid_weight_components(
        reference.decorated_graphene_hamiltonian,
        points,
        weights,
        np.zeros(3),
        temperature=0.1,
    )
    np.testing.assert_allclose(zero.total, 0.0, atol=1e-10)
    np.testing.assert_allclose(zero.conventional, 0.0, atol=1e-10)
    np.testing.assert_allclose(zero.geometric, 0.0, atol=1e-10)


def test_cpp_quantum_geometry_and_flat_band_match_python() -> None:
    points, weights = _k_grid(3)
    cpp = qm.core.quantum_geometry(
        reference.decorated_graphene_hamiltonian,
        reference.decorated_graphene_derivative,
        points,
        weights,
        band_index=1,
    )
    python = reference._python_decorated_graphene_quantum_geometry(
        points, weights, band_index=1
    )
    np.testing.assert_allclose(cpp.qgt, python.qgt, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(cpp.metric, python.metric, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(
        cpp.berry_curvature, python.berry_curvature, atol=1e-10, rtol=1e-10
    )
    np.testing.assert_allclose(cpp.energies, python.energies, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(np.asarray(cpp.qgt_k), python.qgt_k, atol=1e-10, rtol=1e-10)

    cpp_flat = qm.core.flat_band_geometry(
        reference.decorated_graphene_hamiltonian,
        reference.decorated_graphene_derivative,
        points,
        weights,
    )
    python_flat = reference._python_decorated_graphene_flat_band_geometry(points, weights)
    assert cpp_flat.band_index == python_flat.band_index
    assert cpp_flat.flatness == pytest.approx(python_flat.flatness, abs=1e-12)
    assert cpp_flat.mean_energy == pytest.approx(python_flat.mean_energy, abs=1e-12)
    np.testing.assert_allclose(cpp_flat.qgt, python_flat.qgt, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(cpp_flat.metric, python_flat.metric, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(
        reference.decorated_graphene_flat_band_qgt(points[0]),
        cpp_flat.qgt_k[0],
        atol=1e-10,
        rtol=1e-10,
    )
