r"""Decorated-Lieb model and Hamiltonian-agnostic C++ response interface.

Conventions
-----------
The orbital order is ``(A, B, C, D)``.  A is the corner site, B and C are the
edge-center sites of the Lieb lattice, and D is an additional site at the A
position coupled only to A in the same unit cell by ``V`` (the decorated Lieb
lattice of Penttilä, Huhtinen & Törmä, Commun. Phys. (2025),
doi:10.1038/s42005-025-01964-y).  The normal-state Hamiltonian is

.. math::

   H(k) = \begin{pmatrix}
   -\mu & -2t\cos(\pi k_x) & -2t\cos(\pi k_y) & V \\
   -2t\cos(\pi k_x) & -\mu & 0 & 0 \\
   -2t\cos(\pi k_y) & 0 & -\mu & 0 \\
   V & 0 & 0 & -\mu
   \end{pmatrix}

where :math:`k_x, k_y` are reduced coordinates.  The lattice is bipartite with
sublattices ``(A)`` and ``(B, C, D)`` and hosts **two exactly flat bands at
energy ``-mu``** whose states reside on the ``(B, C, D)`` orbitals, giving the
flat-band ratio ``Nf/Nof = 2/3``.  The flat bands are separated from the
dispersive bands by a gap of order ``V`` (they do not touch at the zone
corner, unlike the original Lieb lattice), so their integrated quantum metric
is finite.

All momenta and derivatives use reduced coordinates.  The superfluid weight
is the curvature of the condensation grand potential
``Omega(Delta,q)-Omega(0,q)`` with respect to pairing momentum ``q``.
Quantum geometry uses

``Q_ij = <partial_i u|(1 - |u><u|)|partial_j u>``,
``g_ij = Re(Q_ij)``, and ``Omega_ij = -2 Im(Q_ij)``.

Note: because the two flat bands are degenerate, the single-band geometry
returned by :func:`flat_band_geometry` / :func:`quantum_geometry` is not gauge
invariant within the flat-band subspace.  Gauge-invariant statements about the
flat bands require the non-Abelian (subspace) quantum geometric tensor, i.e.
the projector onto both flat bands; a NumPy reference for this is provided in
the paper-verification example.

The public response and geometry API delegates to the Hamiltonian-agnostic
C++ kernels in ``quant_met.core``.  This module supplies the decorated-Lieb
Hamiltonian and derivative callbacks in Python.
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


def decorated_lieb_hamiltonian(
    k: npt.ArrayLike,
    hopping: float = 1.0,
    decoration: float = 1.0,
    chemical_potential: float = 0.0,
) -> ComplexArray:
    r"""Return the decorated-Lieb Hamiltonian in the ``(A, B, C, D)`` basis.

    A is the corner site, B and C are the edge-center sites, and D is an
    additional site at the A position coupled only to A in the same unit cell
    by ``decoration`` (V).  Uses reduced coordinates.

    .. math::

        H = \begin{pmatrix}
        -\mu & -2t\cos(\pi k_x) & -2t\cos(\pi k_y) & V \\
        -2t\cos(\pi k_x) & -\mu & 0 & 0 \\
        -2t\cos(\pi k_y) & 0 & -\mu & 0 \\
        V & 0 & 0 & -\mu
        \end{pmatrix}
    """
    point = _k_point(k)
    kx, ky = point[0], point[1]

    h = np.zeros((4, 4), dtype=np.complex128)
    # Nearest-neighbor Lieb hopping: A-B along x, A-C along y
    h[0, 1] = -2.0 * hopping * np.cos(np.pi * kx)
    h[1, 0] = h[0, 1]
    h[0, 2] = -2.0 * hopping * np.cos(np.pi * ky)
    h[2, 0] = h[0, 2]
    # Decoration: D coupled only to A in the same unit cell
    h[0, 3] = decoration
    h[3, 0] = decoration
    # B-C, B-D, C-D hoppings are zero

    # Chemical potential
    h[np.diag_indices(4)] = -chemical_potential
    return h


def decorated_lieb_derivative(
    k: npt.ArrayLike, direction: int | str, hopping: float = 1.0
) -> ComplexArray:
    """Return ``dH/dk_direction`` in reduced coordinates.

    ``direction`` can be ``0``/``"x"`` or ``1``/``"y"``.  The decoration
    hopping is k-independent and does not contribute.
    """
    point = _k_point(k)
    kx, ky = point[0], point[1]

    if direction in (0, "x"):
        d = np.zeros((4, 4), dtype=np.complex128)
        d[0, 1] = 2.0 * hopping * np.pi * np.sin(np.pi * kx)
        d[1, 0] = d[0, 1]
        return d
    elif direction in (1, "y"):
        d = np.zeros((4, 4), dtype=np.complex128)
        d[0, 2] = 2.0 * hopping * np.pi * np.sin(np.pi * ky)
        d[2, 0] = d[0, 2]
        return d
    else:
        raise ValueError("direction must be 0/'x' or 1/'y'")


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
    """Detect and calculate flat-band geometry using the generic C++ kernel.

    With two degenerate flat bands this returns the geometry of a single
    band; see the module docstring for the gauge-invariant subspace
    (non-Abelian) alternative.
    """
    result = qm.core.flat_band_geometry(
        hamiltonian,
        derivative,
        np.asarray(k_points, dtype=float),
        np.asarray(weights, dtype=float),
        flatness_tol=flatness_tol,
        degeneracy_tol=degeneracy_tol,
    )
    return _flat_result(result)


def _decorated_lieb_callbacks(
    hopping: float, decoration: float, chemical_potential: float
) -> tuple[Hamiltonian, Derivative]:
    return (
        partial(
            decorated_lieb_hamiltonian,
            hopping=hopping,
            decoration=decoration,
            chemical_potential=chemical_potential,
        ),
        partial(decorated_lieb_derivative, hopping=hopping),
    )


def decorated_lieb_quantum_geometry(
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    band_index: int = 1,
    *,
    hopping: float = 1.0,
    decoration: float = 1.0,
    chemical_potential: float = 0.0,
) -> QuantumGeometryResult:
    """Calculate normal-state quantum geometry for a decorated-Lieb band."""
    hamiltonian, derivative = _decorated_lieb_callbacks(hopping, decoration, chemical_potential)
    return quantum_geometry(hamiltonian, derivative, k_points, weights, band_index)


def decorated_lieb_flat_band_geometry(
    k_points: npt.ArrayLike,
    weights: npt.ArrayLike,
    *,
    hopping: float = 1.0,
    decoration: float = 1.0,
    chemical_potential: float = 0.0,
    flatness_tol: float = 1e-8,
) -> FlatBandGeometryResult:
    """Identify the flattest band and calculate its quantum geometry.

    Note the two flat bands are degenerate; see the module docstring regarding
    the gauge-invariant subspace geometry.
    """
    hamiltonian, derivative = _decorated_lieb_callbacks(hopping, decoration, chemical_potential)
    return flat_band_geometry(
        hamiltonian,
        derivative,
        k_points,
        weights,
        flatness_tol=flatness_tol,
    )
