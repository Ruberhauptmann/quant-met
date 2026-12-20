r"""Decorated-graphene model and Hamiltonian-agnostic C++ response interface.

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

The public response and geometry API delegates to the Hamiltonian-agnostic C++
kernels in ``quant_met.core``.  This module supplies the decorated-graphene
Hamiltonian and derivative callbacks in Python.  Independent NumPy reference
implementations are kept in ``tests/decorated_graphene_reference.py``.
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
Derivative = Callable[[FloatArray, int], ComplexArray]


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


def superfluid_weight_self_consistent(
    hamiltonian: Hamiltonian,
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    hubbard_int_orbital_basis: npt.ArrayLike,
    temperature: float = 0.0,
    *,
    q_step: float = 0.005,
    richardson: bool = True,
    epsilon: float = 1e-4,
    max_iter: int = 2000,
    mixing: float = 0.2,
) -> SuperfluidWeightResult:
    """Calculate superfluid weight with self-consistent gap at each q.

    Solves the gap equation self-consistently at each pairing momentum q,
    then computes the curvature of the condensation grand potential.
    """
    result = qm.core.superfluid_weight_self_consistent(
        hamiltonian,
        np.asarray(k_points, dtype=float),
        np.asarray(weights, dtype=float),
        np.asarray(hubbard_int_orbital_basis, dtype=float),
        temperature=temperature,
        q_step=q_step,
        richardson=richardson,
        epsilon=epsilon,
        max_iter=max_iter,
        mixing=mixing,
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
