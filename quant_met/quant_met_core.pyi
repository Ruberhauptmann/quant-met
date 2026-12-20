import typing
from collections.abc import Callable

import numpy as np
import numpy.typing as npt

KPoint: typing.TypeAlias = tuple[float, float, float]
FormFactor: typing.TypeAlias = Callable[[KPoint], complex]
Hamiltonian: typing.TypeAlias = Callable[[npt.NDArray[np.float64]], np.ndarray]
Derivative: typing.TypeAlias = Callable[[npt.NDArray[np.float64], int], np.ndarray]


@typing.overload
def gap_equation() -> np.ndarray:
    """Solve the three-orbital example self-consistently."""


@typing.overload
def gap_equation(
    h_k: list[np.ndarray],
    h_q_minus_k: list[np.ndarray],
    weights: np.ndarray,
    hubbard_int_orbital_basis: np.ndarray,
    delta_orbital_basis: np.ndarray,
    beta: float,
    k_points: list[KPoint] | None = None,
    form_factor: FormFactor | None = None,
) -> np.ndarray:
    """Calculate one BdG gap-equation iteration."""


def self_consistency_loop(
    h_k: list[np.ndarray],
    h_q_minus_k: list[np.ndarray],
    weights: np.ndarray,
    hubbard_int_orbital_basis: np.ndarray,
    beta: float,
    epsilon: float,
    max_iter: int,
    delta_init: np.ndarray,
    mixing: float = 0.2,
    k_points: list[KPoint] | None = None,
    form_factor: FormFactor | None = None,
) -> np.ndarray:
    """Solve the BdG gap equation self-consistently."""


def scale_matrix_parallel(input: np.ndarray, factor: float) -> np.ndarray:
    """Scales a complex matrix concurrently using OpenMP."""


class SuperfluidWeightResult:
    tensor: np.ndarray
    grand_potential: float
    q_step: float
    richardson: bool


class SuperfluidWeightComponentsResult:
    total: np.ndarray
    conventional: np.ndarray
    geometric: np.ndarray
    response_step: float


class QuantumGeometryResult:
    band_index: int
    qgt: np.ndarray
    metric: np.ndarray
    berry_curvature: np.ndarray
    qgt_k: list[np.ndarray]
    energies: np.ndarray


class FlatBandGeometryResult:
    band_index: int
    flatness: float
    mean_energy: float
    qgt: np.ndarray
    metric: np.ndarray
    berry_curvature: np.ndarray
    qgt_k: list[np.ndarray]
    energies: np.ndarray


def superfluid_weight(
    hamiltonian: Hamiltonian,
    k_points: np.ndarray,
    weights: np.ndarray,
    delta_orbital_basis: np.ndarray,
    temperature: float = 0.0,
    q_step: float = 0.005,
    richardson: bool = True,
) -> SuperfluidWeightResult:
    """Total fixed-gap superfluid weight for a supplied Hamiltonian."""


def superfluid_weight_self_consistent(
    hamiltonian: Hamiltonian,
    k_points: np.ndarray,
    weights: np.ndarray,
    hubbard_int_orbital_basis: np.ndarray,
    temperature: float = 0.0,
    q_step: float = 0.005,
    richardson: bool = True,
    epsilon: float = 1e-4,
    max_iter: int = 2000,
    mixing: float = 0.2,
) -> SuperfluidWeightResult:
    """Self-consistent superfluid weight for a supplied Hamiltonian."""


def superfluid_weight_components(
    hamiltonian: Hamiltonian,
    k_points: np.ndarray,
    weights: np.ndarray,
    delta_orbital_basis: np.ndarray,
    temperature: float = 0.0,
    response_step: float = 2e-4,
    degeneracy_tol: float = 1e-10,
) -> SuperfluidWeightComponentsResult:
    """Band-resolved conventional and geometric superfluid-weight response."""


def quantum_geometry(
    hamiltonian: Hamiltonian,
    derivative: Derivative,
    k_points: np.ndarray,
    weights: np.ndarray,
    band_index: int = 1,
    degeneracy_tol: float = 1e-8,
) -> QuantumGeometryResult:
    """Normal-state quantum geometry for a supplied Hamiltonian and derivative."""


def flat_band_geometry(
    hamiltonian: Hamiltonian,
    derivative: Derivative,
    k_points: np.ndarray,
    weights: np.ndarray,
    flatness_tol: float = 1e-8,
    degeneracy_tol: float = 1e-8,
) -> FlatBandGeometryResult:
    """Flat-band quantum geometry for a supplied Hamiltonian and derivative."""
