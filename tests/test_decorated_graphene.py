"""Independent numerical checks for the decorated-graphene reference layer."""

from __future__ import annotations

import numpy as np
import pytest  # ty: ignore

from quant_met.decorated_graphene import (
    decorated_graphene_flat_band_geometry,
    decorated_graphene_flat_band_qgt,
    decorated_graphene_hamiltonian,
    decorated_graphene_quantum_geometry,
    superfluid_weight,
    superfluid_weight_components,
)


def _k_grid(n_k: int) -> tuple[np.ndarray, np.ndarray]:
    coordinates = (np.arange(n_k, dtype=float) + 0.5) / n_k - 0.5
    kx, ky = np.meshgrid(coordinates, coordinates, indexing="ij")
    points = np.column_stack((kx.ravel(), ky.ravel(), np.zeros(n_k * n_k)))
    return points, np.full(n_k * n_k, 1.0 / (n_k * n_k))


def _bdg(h_k: np.ndarray, h_q_minus_k: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Independent BdG construction used by the response reference."""
    n = delta.size
    result = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    result[:n, :n] = h_k
    result[n:, n:] = -h_q_minus_k.conj()
    result[n:, :n] = np.diag(delta)
    result[:n, n:] = np.diag(delta).conj().T
    return result


def _response_superfluid_weight(
    k_points: np.ndarray,
    weights: np.ndarray,
    delta: np.ndarray,
    temperature: float,
    dq: float = 2e-4,
) -> np.ndarray:
    """Perturbative grand-potential response, independent of finite-q free energy."""
    assert temperature > 0
    beta = 1.0 / temperature
    n_orbitals = delta.size
    n_bdg = 2 * n_orbitals
    result = np.zeros((2, 2), dtype=float)

    def hamiltonian(k: np.ndarray, q: np.ndarray) -> np.ndarray:
        return _bdg(
            decorated_graphene_hamiltonian(k),
            decorated_graphene_hamiltonian(q - k),
            delta,
        )

    zero = np.zeros(3)
    for k, weight in zip(k_points, weights, strict=True):
        h0 = hamiltonian(k, zero)
        energies, eigenvectors = np.linalg.eigh(h0)
        fermi = 1.0 / (1.0 + np.exp(beta * energies))
        first_derivative = fermi - 0.5
        second_derivative = -beta * fermi * (1.0 - fermi)

        first_q_derivative = []
        second_q_derivative = np.zeros((2, 2, n_bdg, n_bdg), dtype=np.complex128)
        for direction in range(2):
            displacement = np.zeros(3)
            displacement[direction] = dq
            first_q_derivative.append(
                (hamiltonian(k, displacement) - hamiltonian(k, -displacement)) / (2 * dq)
            )
            second_q_derivative[direction, direction] = (
                hamiltonian(k, displacement)
                - 2 * h0
                + hamiltonian(k, -displacement)
            ) / dq**2
        dx = np.array([dq, 0.0, 0.0])
        dy = np.array([0.0, dq, 0.0])
        second_q_derivative[0, 1] = second_q_derivative[1, 0] = (
            hamiltonian(k, dx + dy)
            - hamiltonian(k, dx - dy)
            - hamiltonian(k, -dx + dy)
            + hamiltonian(k, -dx - dy)
        ) / (4 * dq**2)

        first_q_derivative = [
            eigenvectors.conj().T @ derivative @ eigenvectors
            for derivative in first_q_derivative
        ]
        second_q_derivative = np.asarray(
            [
                [eigenvectors.conj().T @ second_q_derivative[i, j] @ eigenvectors for j in range(2)]
                for i in range(2)
            ]
        )

        for i in range(2):
            for j in range(2):
                value = np.sum(first_derivative * np.real(np.diag(second_q_derivative[i, j])))
                value += np.sum(
                    second_derivative * np.real(np.diag(first_q_derivative[i]) * np.diag(first_q_derivative[j]))
                )
                interband = 0.0j
                for a in range(n_bdg):
                    for b in range(n_bdg):
                        if a == b:
                            continue
                        difference = energies[a] - energies[b]
                        if abs(difference) < 1e-7:
                            mean_energy = 0.5 * (energies[a] + energies[b])
                            mean_fermi = 1.0 / (1.0 + np.exp(beta * mean_energy))
                            coefficient = -beta * mean_fermi * (1.0 - mean_fermi)
                        else:
                            coefficient = (fermi[a] - fermi[b]) / difference
                        interband += 0.5 * coefficient * (
                            first_q_derivative[i][a, b] * first_q_derivative[j][b, a]
                            + first_q_derivative[j][a, b] * first_q_derivative[i][b, a]
                        )
                result[i, j] += weight * np.real(value + interband)
    return 0.5 * (result + result.T)


def test_flat_band_spectrum_and_direct_qgt() -> None:
    rng = np.random.default_rng(1234)
    for k in rng.random((12, 3)):
        h = decorated_graphene_hamiltonian(k, hopping=1.2, decoration=0.8)
        f = 1.2 * (
            1 + np.exp(-2j * np.pi * k[0]) + np.exp(-2j * np.pi * k[1])
        )
        expected = np.sqrt(abs(f) ** 2 + 0.8**2)
        np.testing.assert_allclose(np.linalg.eigvalsh(h), [-expected, 0, expected], atol=1e-12)

        direct = decorated_graphene_flat_band_qgt(k, hopping=1.2, decoration=0.8)
        spectral = decorated_graphene_quantum_geometry(
            k[None, :], np.array([1.0]), band_index=1, hopping=1.2, decoration=0.8
        ).qgt_k[0]
        np.testing.assert_allclose(direct, spectral, atol=1e-10, rtol=1e-10)


def test_flat_band_projector_qgt() -> None:
    k = np.array([0.13, 0.27, 0.0])
    step = 1e-4

    def projector(point: np.ndarray) -> np.ndarray:
        _, eigenvectors = np.linalg.eigh(decorated_graphene_hamiltonian(point))
        vector = eigenvectors[:, 1]
        return np.outer(vector, vector.conj())

    p = projector(k)
    derivatives = []
    for direction in range(2):
        displacement = np.zeros(3)
        displacement[direction] = step
        derivatives.append((projector(k + displacement) - projector(k - displacement)) / (2 * step))
    projector_qgt = np.array(
        [[np.trace(p @ derivatives[i] @ derivatives[j]) for j in range(2)] for i in range(2)]
    )
    np.testing.assert_allclose(
        projector_qgt, decorated_graphene_flat_band_qgt(k), atol=2e-6, rtol=2e-6
    )


def test_flat_band_geometry_detection() -> None:
    points, weights = _k_grid(5)
    result = decorated_graphene_flat_band_geometry(points, weights, decoration=1.3)
    assert result.band_index == 1
    assert result.flatness < 1e-10
    assert abs(result.mean_energy) < 1e-10
    np.testing.assert_allclose(result.metric, result.metric.T, atol=1e-12)
    np.testing.assert_allclose(result.berry_curvature, -result.berry_curvature.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(result.metric)) > -1e-10


def test_superfluid_weight_matches_independent_response() -> None:
    points, weights = _k_grid(3)
    delta = np.array([0.1, 0.2, 0.3], dtype=np.complex128)
    temperature = 0.1
    actual = superfluid_weight(
        decorated_graphene_hamiltonian,
        points,
        weights,
        delta,
        temperature=temperature,
        q_step=0.005,
    ).tensor
    expected = _response_superfluid_weight(
        points, weights, delta, temperature
    ) - _response_superfluid_weight(points, weights, np.zeros(3), temperature)
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)


def test_zero_pairing_vanishes_with_k_grid_convergence() -> None:
    residuals = []
    for n_k in (6, 10, 14):
        points, weights = _k_grid(n_k)
        result = superfluid_weight(
            decorated_graphene_hamiltonian,
            points,
            weights,
            np.zeros(3),
            temperature=0.1,
            q_step=0.005,
        )
        residuals.append(float(np.max(np.abs(result.tensor))))
    assert max(residuals) < 1e-10


def test_k_grid_convergence_of_response_and_flat_geometry() -> None:
    delta = np.array([0.1, 0.2, 0.3], dtype=np.complex128)
    results = []
    metrics = []
    for n_k in (8, 12):
        points, weights = _k_grid(n_k)
        results.append(
            superfluid_weight(
                decorated_graphene_hamiltonian,
                points,
                weights,
                delta,
                temperature=0.1,
                q_step=0.005,
            ).tensor
        )
        metrics.append(decorated_graphene_flat_band_geometry(points, weights).metric)
    np.testing.assert_allclose(results[0], results[1], atol=0.02, rtol=0.02)
    np.testing.assert_allclose(metrics[0], metrics[1], atol=0.05, rtol=0.01)


def test_components_sum_and_zero_pairing() -> None:
    points, weights = _k_grid(3)
    delta = np.array([0.1, 0.2, 0.3], dtype=np.complex128)
    result = superfluid_weight_components(
        decorated_graphene_hamiltonian, points, weights, delta, temperature=0.1
    )
    np.testing.assert_allclose(
        result.conventional + result.geometric, result.total, atol=1e-12
    )
    total = superfluid_weight(
        decorated_graphene_hamiltonian,
        points,
        weights,
        delta,
        temperature=0.1,
        q_step=0.005,
    ).tensor
    np.testing.assert_allclose(result.total, total, atol=2e-4, rtol=2e-4)

    zero = superfluid_weight_components(
        decorated_graphene_hamiltonian,
        points,
        weights,
        np.zeros(3),
        temperature=0.1,
    )
    np.testing.assert_allclose(zero.total, 0.0, atol=1e-10)
    np.testing.assert_allclose(zero.conventional, 0.0, atol=1e-10)
    np.testing.assert_allclose(zero.geometric, 0.0, atol=1e-10)


def test_single_band_has_no_geometric_contribution() -> None:
    points, weights = _k_grid(4)

    def square_hamiltonian(k: np.ndarray) -> np.ndarray:
        energy = -2.0 * (np.cos(2 * np.pi * k[0]) + np.cos(2 * np.pi * k[1]))
        return np.array([[energy]], dtype=np.complex128)

    result = superfluid_weight_components(
        square_hamiltonian,
        points,
        weights,
        np.array([0.2], dtype=np.complex128),
        temperature=0.1,
    )
    np.testing.assert_allclose(result.geometric, 0.0, atol=1e-10)
    np.testing.assert_allclose(result.conventional, result.total, atol=1e-10)


def test_q_step_richardson_refinement() -> None:
    points, weights = _k_grid(6)
    delta = np.array([0.1, 0.2, 0.3], dtype=np.complex128)
    coarse = superfluid_weight(
        decorated_graphene_hamiltonian,
        points,
        weights,
        delta,
        temperature=0.1,
        q_step=0.02,
        richardson=False,
    ).tensor
    fine = superfluid_weight(
        decorated_graphene_hamiltonian,
        points,
        weights,
        delta,
        temperature=0.1,
        q_step=0.01,
        richardson=False,
    ).tensor
    extrapolated = superfluid_weight(
        decorated_graphene_hamiltonian,
        points,
        weights,
        delta,
        temperature=0.1,
        q_step=0.01,
        richardson=True,
    ).tensor
    assert np.linalg.norm(extrapolated - fine) < np.linalg.norm(coarse - fine)


def test_invalid_degenerate_band_is_reported() -> None:
    # V=0 and f=0 makes all three normal-state levels degenerate at this point.
    with pytest.raises(ValueError, match="Degenerate bands"):
        decorated_graphene_quantum_geometry(
            np.array([[1.0 / 3.0, 2.0 / 3.0, 0.0]]),
            np.array([1.0]),
            band_index=1,
            decoration=0.0,
        )
