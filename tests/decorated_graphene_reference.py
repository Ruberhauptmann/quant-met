r"""Test-only NumPy reference calculations for decorated graphene.

This module is support code for independent cross-language regression tests;
production calculations use quant_met.decorated_graphene and the C++ core.

Conventions
-----------
The orbital order is ``(A, B, D)``.  The normal-state Hamiltonian is

.. math::

   H(k) = \begin{pmatrix}
   -\mu & f(k) & V \\
   f(k)^* & -\mu & 0 \\
   V & 0 & -\mu
   \end{pmatrix}, \qquad
   f(k) = t\left(1 + e^{-2\pi i k_x} + e^{-2\pi i k_y}\right).

All momenta and derivatives use reduced coordinates.  The superfluid weight is
the curvature of the condensation grand potential ``Omega(Delta,q)-Omega(0,q)``
with respect to pairing momentum ``q``; it is not a self-consistent ``Delta(q)``
response.  Quantum geometry uses

``Q_ij = <partial_i u|(1 - |u><u|)|partial_j u>``,
``g_ij = Re(Q_ij)``, and ``Omega_ij = -2 Im(Q_ij)``.

Both the total superfluid weight and a band-resolved conventional/geometric
response are implemented.  The component split uses normal-state intraband versus
interband hole-current matrix elements and is checked against the independent
condensation free-energy curvature.

The public response and geometry API delegates to the Hamiltonian-agnostic C++
kernels in ``quant_met.core``.  This module supplies the decorated-graphene
Hamiltonian and derivative callbacks in Python.  The private ``_python_*``
routines retain independent NumPy implementations for cross-language regression
tests.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
import numpy.typing as npt

import quant_met as qm

FloatArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]
Hamiltonian = Callable[[FloatArray], ComplexArray]


@dataclass(frozen=True)
class SuperfluidWeightResult:
    """Total fixed-gap superfluid weight and its numerical settings."""

    tensor: FloatArray
    grand_potential: float
    q_step: float
    richardson: bool = True


@dataclass(frozen=True)
class SuperfluidWeightComponentsResult:
    """Band-resolved superfluid-weight response and its numerical settings."""

    total: FloatArray
    conventional: FloatArray
    geometric: FloatArray
    response_step: float


@dataclass(frozen=True)
class QuantumGeometryResult:
    """Quantum geometry for one normal-state band."""

    band_index: int
    qgt: ComplexArray
    metric: FloatArray
    berry_curvature: FloatArray
    qgt_k: ComplexArray
    energies: FloatArray


@dataclass(frozen=True)
class FlatBandGeometryResult:
    """Quantum geometry and flatness of the flattest normal-state band."""

    band_index: int
    flatness: float
    mean_energy: float
    qgt: ComplexArray
    metric: FloatArray
    berry_curvature: FloatArray
    qgt_k: ComplexArray
    energies: FloatArray


def _k_point(k: npt.ArrayLike) -> FloatArray:
    point = np.asarray(k, dtype=float)
    if point.shape != (3,):
        raise ValueError("k-points must have shape (3,) in reduced coordinates")
    return point


def _normalised_weights(weights: npt.ArrayLike, n_k: int) -> FloatArray:
    w = np.asarray(weights, dtype=float)
    if w.shape != (n_k,):
        raise ValueError("weights must have one entry per k-point")
    if not np.all(np.isfinite(w)) or np.any(w < 0) or np.sum(w) <= 0:
        raise ValueError("weights must be finite, non-negative, and have a positive sum")
    return w / np.sum(w)


def _beta(temperature: float) -> float:
    if not np.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    return np.inf if temperature == 0 else 1.0 / temperature


def _graphene_f_and_derivative(
    k: FloatArray, hopping: float
) -> tuple[complex, ComplexArray]:
    phase_x = np.exp(-2.0j * np.pi * k[0])
    phase_y = np.exp(-2.0j * np.pi * k[1])
    f = hopping * (1.0 + phase_x + phase_y)
    derivative = np.array(
        [-2.0j * np.pi * hopping * phase_x, -2.0j * np.pi * hopping * phase_y],
        dtype=np.complex128,
    )
    return f, derivative


def decorated_graphene_hamiltonian(
    k: npt.ArrayLike,
    hopping: float = 1.0,
    decoration: float = 1.0,
    chemical_potential: float = 0.0,
) -> ComplexArray:
    """Return the decorated-graphene Hamiltonian in the ``(A, B, D)`` basis."""
    point = _k_point(k)
    f, _ = _graphene_f_and_derivative(point, hopping)
    hamiltonian = np.zeros((3, 3), dtype=np.complex128)
    hamiltonian[0, 1] = f
    hamiltonian[1, 0] = np.conj(f)
    hamiltonian[0, 2] = decoration
    hamiltonian[2, 0] = decoration
    hamiltonian[np.diag_indices(3)] = -chemical_potential
    return hamiltonian


def decorated_graphene_derivative(
    k: npt.ArrayLike, direction: int | str, hopping: float = 1.0
) -> ComplexArray:
    """Return ``dH/dk_direction`` in reduced coordinates.

    ``direction`` can be ``0``/``"x"`` or ``1``/``"y"``.  The decoration
    hopping is k-independent and therefore has zero derivative.
    """
    point = _k_point(k)
    if direction in (0, "x"):
        index = 0
    elif direction in (1, "y"):
        index = 1
    else:
        raise ValueError("direction must be 0/'x' or 1/'y'")
    _, derivative = _graphene_f_and_derivative(point, hopping)
    hamiltonian = np.zeros((3, 3), dtype=np.complex128)
    hamiltonian[0, 1] = derivative[index]
    hamiltonian[1, 0] = np.conj(derivative[index])
    return hamiltonian


def bdg_hamiltonian(
    h_k: ComplexArray,
    h_q_minus_k: ComplexArray,
    delta_orbital_basis: npt.ArrayLike,
) -> ComplexArray:
    """Construct a BdG Hamiltonian from H(k), H(q-k), and orbital gaps."""
    h_k = np.asarray(h_k, dtype=np.complex128)
    h_q_minus_k = np.asarray(h_q_minus_k, dtype=np.complex128)
    delta = np.asarray(delta_orbital_basis, dtype=np.complex128)
    if h_k.ndim != 2 or h_k.shape[0] != h_k.shape[1]:
        raise ValueError("h_k must be a square matrix")
    if h_q_minus_k.shape != h_k.shape or delta.ndim != 1 or delta.size != h_k.shape[0]:
        raise ValueError("Hamiltonian shapes and gap vector are inconsistent")
    n = delta.size
    result = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    result[:n, :n] = h_k
    result[n:, n:] = -h_q_minus_k.conj()
    result[n:, :n] = np.diag(delta)
    result[:n, n:] = np.diag(delta).conj().T
    return result


def _band_grand_potential(energies: npt.ArrayLike, beta: float) -> float:
    energies = np.asarray(energies, dtype=float)
    if np.isinf(beta):
        return float(-0.5 * np.sum(np.abs(energies)))
    x = 0.5 * beta * energies
    # log(2*cosh(x)) evaluated without overflow.
    log_two_cosh = np.abs(x) + np.log1p(np.exp(-2.0 * np.abs(x)))
    return float(-np.sum(log_two_cosh) / beta)


def _grand_potential_from_h_k(
    h_k: ComplexArray,
    hamiltonian: Hamiltonian,
    k_points: FloatArray,
    weights: FloatArray,
    delta: ComplexArray,
    beta: float,
    q: FloatArray,
) -> float:
    total = 0.0
    for k, h, weight in zip(k_points, h_k, weights, strict=True):
        h_q_minus_k = np.asarray(hamiltonian(q - k), dtype=np.complex128)
        energies = np.linalg.eigvalsh(bdg_hamiltonian(h, h_q_minus_k, delta))
        total += weight * _band_grand_potential(energies, beta)
    return float(total)


def bdg_grand_potential(
    hamiltonian: Hamiltonian,
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    delta_orbital_basis: npt.ArrayLike,
    temperature: float = 0.0,
    q: npt.ArrayLike | None = None,
) -> float:
    """Return the fixed-gap BdG grand potential per unit cell.

    The k-point weights are normalized internally.  ``q`` is a three-component
    reduced pairing momentum and defaults to zero.
    """
    points = np.asarray(k_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError("k_points must have shape (number_of_k_points, 3)")
    w = _normalised_weights(weights, points.shape[0])
    delta = np.asarray(delta_orbital_basis, dtype=np.complex128)
    if delta.ndim != 1 or delta.size == 0:
        raise ValueError("delta_orbital_basis must be a non-empty vector")
    q_point = np.zeros(3) if q is None else _k_point(q)
    h_k = np.asarray([hamiltonian(k) for k in points], dtype=np.complex128)
    return _grand_potential_from_h_k(
        h_k, hamiltonian, points, w, delta, _beta(temperature), q_point
    )


def _python_superfluid_weight(
    hamiltonian: Hamiltonian,
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    delta_orbital_basis: npt.ArrayLike,
    temperature: float = 0.0,
    *,
    q_step: float = 0.005,
    richardson: bool = True,
) -> SuperfluidWeightResult:
    """Calculate the total fixed-gap superfluid-weight tensor.

    The tensor is obtained from central second derivatives of the condensation
    grand potential ``Omega(Delta,q)-Omega(0,q)`` with respect to ``q_x`` and
    ``q_y``.  The returned tensor uses
    reduced-coordinate momentum units.  ``q_step`` controls the finite-
    difference error and should be included in convergence studies.  By
    default, two step sizes are combined with Richardson extrapolation;
    set ``richardson=False`` to inspect the raw second-order result.
    """
    if not np.isfinite(q_step) or q_step <= 0:
        raise ValueError("q_step must be finite and positive")
    points = np.asarray(k_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError("k_points must have shape (number_of_k_points, 3)")
    w = _normalised_weights(weights, points.shape[0])
    delta = np.asarray(delta_orbital_basis, dtype=np.complex128)
    if delta.ndim != 1 or delta.size == 0:
        raise ValueError("delta_orbital_basis must be a non-empty vector")
    beta = _beta(temperature)
    h_k = np.asarray([hamiltonian(k) for k in points], dtype=np.complex128)
    normal_delta = np.zeros_like(delta)

    def grand_potential(q: FloatArray) -> float:
        paired = _grand_potential_from_h_k(h_k, hamiltonian, points, w, delta, beta, q)
        normal = _grand_potential_from_h_k(
            h_k, hamiltonian, points, w, normal_delta, beta, q
        )
        return paired - normal

    zero = np.zeros(3)
    potential_zero = grand_potential(zero)

    def central_tensor(step: float) -> FloatArray:
        result = np.zeros((2, 2), dtype=float)
        for direction in range(2):
            displacement = np.zeros(3)
            displacement[direction] = step
            result[direction, direction] = (
                grand_potential(displacement)
                - 2.0 * potential_zero
                + grand_potential(-displacement)
            ) / step**2

        displacement_x = np.array([step, 0.0, 0.0])
        displacement_y = np.array([0.0, step, 0.0])
        mixed = (
            grand_potential(displacement_x + displacement_y)
            - grand_potential(displacement_x - displacement_y)
            - grand_potential(-displacement_x + displacement_y)
            + grand_potential(-displacement_x - displacement_y)
        ) / (4.0 * step**2)
        result[0, 1] = mixed
        result[1, 0] = mixed
        return result

    tensor = central_tensor(q_step)
    if richardson:
        fine_tensor = central_tensor(0.5 * q_step)
        tensor = (4.0 * fine_tensor - tensor) / 3.0
    tensor = 0.5 * (tensor + tensor.T)
    return SuperfluidWeightResult(tensor, potential_zero, q_step, richardson)


def _python_superfluid_weight_components(
    hamiltonian: Hamiltonian,
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    delta_orbital_basis: npt.ArrayLike,
    temperature: float = 0.0,
    *,
    response_step: float = 2e-4,
    degeneracy_tol: float = 1e-10,
) -> SuperfluidWeightComponentsResult:
    """Calculate condensation-response conventional and geometric contributions.

    Both the paired and normal-state responses are evaluated and subtracted,
    so zero pairing gives exactly zero total and component responses on any
    k-grid.  The split uses normal-state intraband hole-current matrix elements
    for the conventional part and the remaining interband/cross terms for the
    geometric part.  At zero temperature, the raw response uses a large-beta
    (``1e6``) numerical limit.
    """
    paired = _superfluid_weight_components_raw(
        hamiltonian,
        k_points,
        weights,
        delta_orbital_basis,
        temperature,
        response_step=response_step,
        degeneracy_tol=degeneracy_tol,
    )
    normal = _superfluid_weight_components_raw(
        hamiltonian,
        k_points,
        weights,
        np.zeros_like(np.asarray(delta_orbital_basis, dtype=np.complex128)),
        temperature,
        response_step=response_step,
        degeneracy_tol=degeneracy_tol,
    )
    total = paired.total - normal.total
    conventional = paired.conventional - normal.conventional
    geometric = total - conventional
    return SuperfluidWeightComponentsResult(
        total, conventional, geometric, response_step
    )


def _superfluid_weight_components_raw(
    hamiltonian: Hamiltonian,
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    delta_orbital_basis: npt.ArrayLike,
    temperature: float = 0.0,
    *,
    response_step: float = 2e-4,
    degeneracy_tol: float = 1e-10,
) -> SuperfluidWeightComponentsResult:
    """Calculate band-resolved conventional and geometric response contributions.

    The split is performed in the normal-state hole-band basis at ``-k``:
    intraband current/second-derivative matrix elements define the conventional
    part, while interband and cross terms define the geometric remainder.  The
    total is constrained to equal the full perturbative response.  At zero
    temperature, a large-beta (``1e6``) numerical limit is used for the response
    coefficients; :func:`superfluid_weight` remains the exact zero-temperature
    free-energy calculation.
    """
    if not np.isfinite(response_step) or response_step <= 0:
        raise ValueError("response_step must be finite and positive")
    if not np.isfinite(degeneracy_tol) or degeneracy_tol < 0:
        raise ValueError("degeneracy_tol must be finite and non-negative")
    points = np.asarray(k_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError("k_points must have shape (number_of_k_points, 3)")
    w = _normalised_weights(weights, points.shape[0])
    delta = np.asarray(delta_orbital_basis, dtype=np.complex128)
    if delta.ndim != 1 or delta.size == 0:
        raise ValueError("delta_orbital_basis must be a non-empty vector")
    beta = _beta(temperature)
    if np.isinf(beta):
        beta = 1e6
    h_k = np.asarray([hamiltonian(k) for k in points], dtype=np.complex128)
    n_orbitals = delta.size
    n_bdg = 2 * n_orbitals
    zero = np.zeros(3)
    full = np.zeros((2, 2), dtype=float)
    conventional = np.zeros((2, 2), dtype=float)

    for k_index, (k, weight) in enumerate(zip(points, w, strict=True)):
        def bdg_at(
            q: FloatArray,
            k: FloatArray = k,
            k_index: int = k_index,
        ) -> ComplexArray:
            h_q_minus_k = np.asarray(hamiltonian(q - k), dtype=np.complex128)
            return bdg_hamiltonian(h_k[k_index], h_q_minus_k, delta)

        h0 = bdg_at(zero)
        energies, eigenvectors = np.linalg.eigh(h0)
        x = beta * energies
        fermi = np.empty(n_bdg, dtype=float)
        positive = x >= 0
        exp_negative = np.exp(-x[positive])
        fermi[positive] = exp_negative / (1.0 + exp_negative)
        exp_positive = np.exp(x[~positive])
        fermi[~positive] = 1.0 / (1.0 + exp_positive)
        first_derivative = fermi - 0.5
        second_derivative = -beta * fermi * (1.0 - fermi)

        first_q_derivative = []
        second_q_derivative = np.zeros((2, 2, n_bdg, n_bdg), dtype=np.complex128)
        for direction in range(2):
            displacement = np.zeros(3)
            displacement[direction] = response_step
            plus = bdg_at(displacement)
            minus = bdg_at(-displacement)
            first_q_derivative.append((plus - minus) / (2.0 * response_step))
            second_q_derivative[direction, direction] = (
                plus - 2.0 * h0 + minus
            ) / response_step**2
        displacement_x = np.array([response_step, 0.0, 0.0])
        displacement_y = np.array([0.0, response_step, 0.0])
        second_q_derivative[0, 1] = second_q_derivative[1, 0] = (
            bdg_at(displacement_x + displacement_y)
            - bdg_at(displacement_x - displacement_y)
            - bdg_at(-displacement_x + displacement_y)
            + bdg_at(-displacement_x - displacement_y)
        ) / (4.0 * response_step**2)

        _, hole_eigenvectors = np.linalg.eigh(
            np.asarray(hamiltonian(-k), dtype=np.complex128)
        )

        def to_hole_band(
            matrix: ComplexArray,
            hole_eigenvectors: ComplexArray = hole_eigenvectors,
        ) -> ComplexArray:
            return hole_eigenvectors.T @ matrix[n_orbitals:, n_orbitals:] @ hole_eigenvectors.conj()

        def hole_to_nambu(
            matrix: ComplexArray,
            hole_eigenvectors: ComplexArray = hole_eigenvectors,
        ) -> ComplexArray:
            result = np.zeros((n_bdg, n_bdg), dtype=np.complex128)
            result[n_orbitals:, n_orbitals:] = (
                hole_eigenvectors.conj() @ matrix @ hole_eigenvectors.T
            )
            return result

        def to_bdg(
            matrix: ComplexArray,
            eigenvectors: ComplexArray = eigenvectors,
        ) -> ComplexArray:
            return eigenvectors.conj().T @ matrix @ eigenvectors

        hole_a = [to_hole_band(matrix) for matrix in first_q_derivative]
        hole_b = [
            [to_hole_band(second_q_derivative[i, j]) for j in range(2)]
            for i in range(2)
        ]
        diagonal_a = [np.diag(np.diag(matrix)) for matrix in hole_a]
        diagonal_b = [
            [np.diag(np.diag(matrix)) for matrix in row] for row in hole_b
        ]
        full_a = [to_bdg(matrix) for matrix in first_q_derivative]
        diagonal_a_bdg = [to_bdg(hole_to_nambu(matrix)) for matrix in diagonal_a]
        full_b = [
            [to_bdg(second_q_derivative[i, j]) for j in range(2)]
            for i in range(2)
        ]
        diagonal_b_bdg = [
            [to_bdg(hole_to_nambu(diagonal_b[i][j])) for j in range(2)]
            for i in range(2)
        ]

        coefficients = np.zeros((n_bdg, n_bdg), dtype=float)
        for a in range(n_bdg):
            for b in range(n_bdg):
                if a == b:
                    continue
                difference = energies[a] - energies[b]
                if abs(difference) > degeneracy_tol:
                    coefficients[a, b] = (fermi[a] - fermi[b]) / difference
                else:
                    mean_energy = 0.5 * (energies[a] + energies[b])
                    mean_x = beta * mean_energy
                    if mean_x >= 0:
                        exp_negative = np.exp(-mean_x)
                        mean_fermi = exp_negative / (1.0 + exp_negative)
                    else:
                        exp_positive = np.exp(mean_x)
                        mean_fermi = 1.0 / (1.0 + exp_positive)
                    coefficients[a, b] = -beta * mean_fermi * (1.0 - mean_fermi)

        def linear_response(
            matrix: ComplexArray,
            first_derivative: FloatArray = first_derivative,
        ) -> float:
            return float(np.sum(first_derivative * np.real(np.diag(matrix))))

        def quadratic_response(
            left: ComplexArray,
            right: ComplexArray,
            second_derivative: FloatArray = second_derivative,
            coefficients: FloatArray = coefficients,
        ) -> float:
            diagonal = np.sum(
                second_derivative * np.real(np.diag(left) * np.diag(right))
            )
            interband = 0.5 * np.real(
                np.sum(coefficients * left * right.T)
                + np.sum(coefficients * right * left.T)
            )
            return float(diagonal + interband)

        for i in range(2):
            for j in range(2):
                full[i, j] += weight * (
                    quadratic_response(full_a[i], full_a[j]) + linear_response(full_b[i][j])
                )
                conventional[i, j] += weight * (
                    quadratic_response(diagonal_a_bdg[i], diagonal_a_bdg[j])
                    + linear_response(diagonal_b_bdg[i][j])
                )

    geometric = full - conventional
    full = 0.5 * (full + full.T)
    conventional = 0.5 * (conventional + conventional.T)
    geometric = 0.5 * (geometric + geometric.T)
    return SuperfluidWeightComponentsResult(full, conventional, geometric, response_step)


def quantum_geometry_from_matrices(
    h_k: ComplexArray,
    dh_k: ComplexArray,
    weights: npt.ArrayLike,
    band_index: int,
    *,
    degeneracy_tol: float = 1e-8,
) -> QuantumGeometryResult:
    """Calculate QGT, metric, and Berry curvature from H(k) and dH(k).

    ``h_k`` has shape ``(nk, n, n)`` and ``dh_k`` has shape
    ``(nk, 2, n, n)``.  The returned QGT is a weighted average; ``qgt_k``
    retains the individual k-point values.  Degenerate band pairs are rejected
    because an individual band projector is not defined there.
    """
    h_k = np.asarray(h_k, dtype=np.complex128)
    dh_k = np.asarray(dh_k, dtype=np.complex128)
    if h_k.ndim != 3 or h_k.shape[0] == 0 or h_k.shape[1] != h_k.shape[2]:
        raise ValueError("h_k must have shape (nk, n, n)")
    n_k, n_orbitals, _ = h_k.shape
    if dh_k.shape != (n_k, 2, n_orbitals, n_orbitals):
        raise ValueError("dh_k must have shape (nk, 2, n, n)")
    if not 0 <= band_index < n_orbitals:
        raise ValueError("band_index is outside the available bands")
    if not np.isfinite(degeneracy_tol) or degeneracy_tol < 0:
        raise ValueError("degeneracy_tol must be finite and non-negative")
    w = _normalised_weights(weights, n_k)

    energies = np.empty((n_k, n_orbitals), dtype=float)
    qgt_k = np.zeros((n_k, 2, 2), dtype=np.complex128)
    for k_index in range(n_k):
        energies_k, eigenvectors = np.linalg.eigh(h_k[k_index])
        energies[k_index] = energies_k
        for other_band in range(n_orbitals):
            if other_band == band_index:
                continue
            energy_difference = energies_k[band_index] - energies_k[other_band]
            if abs(energy_difference) <= degeneracy_tol:
                raise ValueError(
                    f"Degenerate bands {band_index} and {other_band} at k-index {k_index}"
                )
            for direction_i in range(2):
                left = np.vdot(
                    eigenvectors[:, band_index],
                    dh_k[k_index, direction_i] @ eigenvectors[:, other_band],
                )
                for direction_j in range(2):
                    right = np.vdot(
                        eigenvectors[:, other_band],
                        dh_k[k_index, direction_j] @ eigenvectors[:, band_index],
                    )
                    qgt_k[k_index, direction_i, direction_j] += (
                        left * right / energy_difference**2
                    )

    qgt = np.tensordot(w, qgt_k, axes=(0, 0))
    metric = np.real(qgt)
    metric = 0.5 * (metric + metric.T)
    berry_curvature = -2.0 * np.imag(qgt)
    berry_curvature = 0.5 * (berry_curvature - berry_curvature.T)
    return QuantumGeometryResult(
        band_index, qgt, metric, berry_curvature, qgt_k, energies
    )


def _decorated_graphene_matrices(
    k_points: FloatArray,
    hopping: float,
    decoration: float,
    chemical_potential: float,
) -> tuple[ComplexArray, ComplexArray]:
    h_k = []
    dh_k = []
    for k in k_points:
        h_k.append(
            decorated_graphene_hamiltonian(k, hopping, decoration, chemical_potential)
        )
        dh_k.append(
            [
                decorated_graphene_derivative(k, 0, hopping),
                decorated_graphene_derivative(k, 1, hopping),
            ]
        )
    return np.asarray(h_k, dtype=np.complex128), np.asarray(dh_k, dtype=np.complex128)


def _python_decorated_graphene_quantum_geometry(
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    band_index: int = 1,
    *,
    hopping: float = 1.0,
    decoration: float = 1.0,
    chemical_potential: float = 0.0,
) -> QuantumGeometryResult:
    """Calculate normal-state quantum geometry for a decorated-graphene band."""
    points = np.asarray(k_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError("k_points must have shape (number_of_k_points, 3)")
    h_k, dh_k = _decorated_graphene_matrices(
        points, hopping, decoration, chemical_potential
    )
    return quantum_geometry_from_matrices(h_k, dh_k, weights, band_index)


def decorated_graphene_flat_band_qgt(
    k: npt.ArrayLike, hopping: float = 1.0, decoration: float = 1.0
) -> ComplexArray:
    """Return the zero-flat-band QGT from its analytic eigenvector.

    The flat-band eigenvector is ``u = (0, V/E, -f/E)`` with
    ``E = sqrt(V**2 + |f|**2)``.  Differentiating this expression directly
    provides an independent reference for the spectral QGT calculation.
    """
    point = _k_point(k)
    f, derivative_f = _graphene_f_and_derivative(point, hopping)
    energy = np.sqrt(decoration**2 + abs(f) ** 2)
    if energy <= 1e-14:
        raise ValueError("The flat-band eigenvector is degenerate at this k-point")
    energy_derivative = np.array(
        [np.real(np.conj(f) * derivative_f[i]) / energy for i in range(2)]
    )
    eigenvector = np.array([0.0, decoration / energy, -f / energy], dtype=np.complex128)
    eigenvector_derivative = []
    for i in range(2):
        eigenvector_derivative.append(
            np.array(
                [
                    0.0,
                    -decoration * energy_derivative[i] / energy**2,
                    -derivative_f[i] / energy + f * energy_derivative[i] / energy**2,
                ],
                dtype=np.complex128,
            )
        )

    qgt = np.zeros((2, 2), dtype=np.complex128)
    for i in range(2):
        for j in range(2):
            qgt[i, j] = np.vdot(eigenvector_derivative[i], eigenvector_derivative[j]) - np.vdot(
                eigenvector_derivative[i], eigenvector
            ) * np.vdot(eigenvector, eigenvector_derivative[j])
    return qgt


def _python_decorated_graphene_flat_band_geometry(
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    *,
    hopping: float = 1.0,
    decoration: float = 1.0,
    chemical_potential: float = 0.0,
    flatness_tol: float = 1e-8,
) -> FlatBandGeometryResult:
    """Identify the flattest band and calculate its quantum geometry."""
    points = np.asarray(k_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
        raise ValueError("k_points must have shape (number_of_k_points, 3)")
    h_k, dh_k = _decorated_graphene_matrices(
        points, hopping, decoration, chemical_potential
    )
    energies = np.asarray([np.linalg.eigvalsh(h) for h in h_k])
    ranges = np.ptp(energies, axis=0)
    band_index = int(np.argmin(ranges))
    flatness = float(ranges[band_index])
    if flatness > flatness_tol:
        raise ValueError(f"The flattest band is not flat within {flatness_tol:g}")
    geometry = quantum_geometry_from_matrices(h_k, dh_k, weights, band_index)
    w = _normalised_weights(weights, points.shape[0])
    return FlatBandGeometryResult(
        band_index=band_index,
        flatness=flatness,
        mean_energy=float(np.average(energies[:, band_index], weights=w)),
        qgt=geometry.qgt,
        metric=geometry.metric,
        berry_curvature=geometry.berry_curvature,
        qgt_k=geometry.qgt_k,
        energies=energies,
    )


# The implementations above are independent NumPy references. The public API
# below delegates to the Hamiltonian-agnostic C++ kernels; only the model
# Hamiltonian and its derivative are constructed here in Python.
Derivative = Callable[[FloatArray, int], ComplexArray]


def _superfluid_result(result: qm.core.SuperfluidWeightResult) -> SuperfluidWeightResult:
    return SuperfluidWeightResult(
        tensor=np.asarray(result.tensor),
        grand_potential=float(result.grand_potential),
        q_step=float(result.q_step),
        richardson=bool(result.richardson),
    )


def _components_result(
    result: qm.core.SuperfluidWeightComponentsResult,
) -> SuperfluidWeightComponentsResult:
    return SuperfluidWeightComponentsResult(
        total=np.asarray(result.total),
        conventional=np.asarray(result.conventional),
        geometric=np.asarray(result.geometric),
        response_step=float(result.response_step),
    )


def _quantum_result(result: qm.core.QuantumGeometryResult) -> QuantumGeometryResult:
    return QuantumGeometryResult(
        band_index=int(result.band_index),
        qgt=np.asarray(result.qgt),
        metric=np.asarray(result.metric),
        berry_curvature=np.asarray(result.berry_curvature),
        qgt_k=np.asarray(result.qgt_k),
        energies=np.asarray(result.energies),
    )


def _flat_result(result: qm.core.FlatBandGeometryResult) -> FlatBandGeometryResult:
    return FlatBandGeometryResult(
        band_index=int(result.band_index),
        flatness=float(result.flatness),
        mean_energy=float(result.mean_energy),
        qgt=np.asarray(result.qgt),
        metric=np.asarray(result.metric),
        berry_curvature=np.asarray(result.berry_curvature),
        qgt_k=np.asarray(result.qgt_k),
        energies=np.asarray(result.energies),
    )


def superfluid_weight(
    hamiltonian: Hamiltonian,
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    delta_orbital_basis: npt.ArrayLike,
    temperature: float = 0.0,
    *,
    q_step: float = 0.005,
    richardson: bool = True,
) -> SuperfluidWeightResult:
    """Calculate a fixed-gap superfluid weight using the generic C++ kernel."""
    result = qm.core.superfluid_weight(
        hamiltonian,
        np.asarray(k_points, dtype=float),
        np.asarray(weights, dtype=float),
        np.asarray(delta_orbital_basis, dtype=np.complex128),
        temperature=temperature,
        q_step=q_step,
        richardson=richardson,
    )
    return _superfluid_result(result)


def superfluid_weight_components(
    hamiltonian: Hamiltonian,
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    delta_orbital_basis: npt.ArrayLike,
    temperature: float = 0.0,
    *,
    response_step: float = 2e-4,
    degeneracy_tol: float = 1e-10,
) -> SuperfluidWeightComponentsResult:
    """Calculate conventional and geometric responses using the C++ kernel."""
    result = qm.core.superfluid_weight_components(
        hamiltonian,
        np.asarray(k_points, dtype=float),
        np.asarray(weights, dtype=float),
        np.asarray(delta_orbital_basis, dtype=np.complex128),
        temperature=temperature,
        response_step=response_step,
        degeneracy_tol=degeneracy_tol,
    )
    return _components_result(result)


def quantum_geometry(
    hamiltonian: Hamiltonian,
    derivative: Derivative,
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    band_index: int = 1,
    *,
    degeneracy_tol: float = 1e-8,
) -> QuantumGeometryResult:
    """Calculate band QGT using caller-supplied Hamiltonian and derivative."""
    result = qm.core.quantum_geometry(
        hamiltonian,
        derivative,
        np.asarray(k_points, dtype=float),
        np.asarray(weights, dtype=float),
        band_index=band_index,
        degeneracy_tol=degeneracy_tol,
    )
    return _quantum_result(result)


def flat_band_geometry(
    hamiltonian: Hamiltonian,
    derivative: Derivative,
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    *,
    flatness_tol: float = 1e-8,
    degeneracy_tol: float = 1e-8,
) -> FlatBandGeometryResult:
    """Detect and calculate flat-band geometry using the generic C++ kernel."""
    result = qm.core.flat_band_geometry(
        hamiltonian,
        derivative,
        np.asarray(k_points, dtype=float),
        np.asarray(weights, dtype=float),
        flatness_tol=flatness_tol,
        degeneracy_tol=degeneracy_tol,
    )
    return _flat_result(result)


def _decorated_callbacks(
    hopping: float, decoration: float, chemical_potential: float
) -> tuple[Hamiltonian, Derivative]:
    return (
        partial(
            decorated_graphene_hamiltonian,
            hopping=hopping,
            decoration=decoration,
            chemical_potential=chemical_potential,
        ),
        partial(decorated_graphene_derivative, hopping=hopping),
    )


def decorated_graphene_quantum_geometry(
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    band_index: int = 1,
    *,
    hopping: float = 1.0,
    decoration: float = 1.0,
    chemical_potential: float = 0.0,
) -> QuantumGeometryResult:
    """Calculate normal-state quantum geometry for a decorated-graphene band."""
    hamiltonian, derivative = _decorated_callbacks(
        hopping, decoration, chemical_potential
    )
    return quantum_geometry(hamiltonian, derivative, k_points, weights, band_index)


def decorated_graphene_flat_band_geometry(
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    *,
    hopping: float = 1.0,
    decoration: float = 1.0,
    chemical_potential: float = 0.0,
    flatness_tol: float = 1e-8,
) -> FlatBandGeometryResult:
    """Identify the flattest band and calculate its quantum geometry."""
    hamiltonian, derivative = _decorated_callbacks(
        hopping, decoration, chemical_potential
    )
    return flat_band_geometry(
        hamiltonian,
        derivative,
        k_points,
        weights,
        flatness_tol=flatness_tol,
    )
