# quant-met

High-performance C++ backend for flat-band BCS superconductivity simulations, with Python bindings.

## Overview

`quant-met` provides a Hamiltonian-agnostic C++ computation engine for studying superconductivity in flat-band systems. It solves the Bogoliubov-de Gennes (BdG) gap equations self-consistently and computes key physical quantities:

- **Gap equations** — self-consistent superconducting order parameters Δ, with support for multiple pairing symmetries (s-wave, d-wave, p-wave, etc.) via k-dependent form factors
- **Critical temperature (Tc)** — bisection-based solver for the superconducting transition temperature
- **Superfluid weight** — stiffness of the superconducting state against phase twists, with both fixed-gap and self-consistent Δ(q) variants, decomposed into conventional and geometric contributions
- **Quantum geometry** — quantum geometric tensor (QGT), quantum metric, and Berry curvature of normal-state bands
- **Flat band detection** — automatic identification and analysis of flat bands

The C++ core is lattice-model agnostic: callers supply the Hamiltonian H(k) and its derivatives as Python callables. Reference implementations are included for square lattice, decorated graphene, Kagome, and Lieb lattices.

## Architecture

```
quant_met/
├── quant_met/                  # Python package
│   ├── __init__.py             # Package entry point
│   └── decorated_graphene.py   # Decorated-graphene model + high-level API
├── src/                        # C++ source
│   ├── bindings.cpp            # pybind11 bindings
│   ├── bdg_solver.cpp          # Gap equation solver
│   ├── bdg_response.cpp        # Superfluid weight & quantum geometry kernels
│   └── main.cpp
├── include/                    # C++ headers
│   ├── bdg_solver.h
│   ├── bdg_response.h
│   └── quant_met.h
├── tests/                      # Python and C++ tests
└── CMakeLists.txt              # Build configuration
```

Example scripts and their outputs live in the sibling directory
`../quant-met-projects/`.

### Dependencies

- **C++17** compiler
- **Eigen3** — linear algebra
- **OpenMP** — parallelization
- **pybind11** — Python bindings
- **Python ≥ 3.11** with NumPy and Matplotlib

## Installation

Using `uv` (recommended):

```bash
# Install development environment
just environment

# Or manually:
uv sync --all-groups
```

Using `pip`:

```bash
pip install -e .
```

## Building the C++ core

The Python package builds the C++ extension automatically via `scikit-build-core`. To build manually with CMake:

```bash
cmake -B build -DQUANT_MET_BUILD_TESTS=ON
cmake --build build
```

## Quick Start

Example scripts live in model subfolders of the sibling `../quant-met-projects/`
directory (e.g. `square-lattice/`, `decorated-graphene/`). Run them from the
repo root with the repo's own environment (`.venv/bin/python`, which has the
compiled `quant_met` package and Matplotlib installed). `PYTHONPATH` points at
the examples directory so the shared helper `bdg_temperature.py` resolves:

### Square lattice gap vs temperature

```bash
PYTHONPATH=../quant-met-projects .venv/bin/python ../quant-met-projects/square-lattice/square_lattice_gap_vs_temperature.py
```

### Decorated graphene

```bash
# Gap vs temperature
PYTHONPATH=../quant-met-projects .venv/bin/python ../quant-met-projects/decorated-graphene/decorated_graphene_gap_vs_temperature.py

# Gap vs pairing momentum q
PYTHONPATH=../quant-met-projects .venv/bin/python ../quant-met-projects/decorated-graphene/decorated_graphene_gap_vs_q.py

# Superfluid weight
PYTHONPATH=../quant-met-projects .venv/bin/python ../quant-met-projects/decorated-graphene/decorated_graphene_superfluid_weight.py

# Superfluid weight vs decoration hopping V
PYTHONPATH=../quant-met-projects .venv/bin/python ../quant-met-projects/decorated-graphene/decorated_graphene_superfluid_weight_vs_v.py
```

### Convergence benchmark

```bash
PYTHONPATH=../quant-met-projects .venv/bin/python ../quant-met-projects/decorated-graphene/decorated_graphene_convergence.py
```

## Python API

### High-level interface (`quant_met.decorated_graphene`)

```python
from quant_met.decorated_graphene import (
    decorated_graphene_hamiltonian,
    decorated_graphene_derivative,
    superfluid_weight,
    superfluid_weight_components,
    quantum_geometry,
    flat_band_geometry,
)

# Define a k-grid
import numpy as np
n_k = 10
coords = (np.arange(n_k) + 0.5) / n_k - 0.5
kx, ky = np.meshgrid(coords, coords, indexing="ij")
k_points = np.column_stack([kx.ravel(), ky.ravel(), np.zeros(n_k * n_k)])
weights = np.full(n_k * n_k, 1.0 / (n_k * n_k))

# Superfluid weight (fixed gap)
from functools import partial
H = partial(decorated_graphene_hamiltonian, hopping=1.0, decoration=1.0)
delta = np.array([0.1, 0.1, 0.1], dtype=np.complex128)
result = superfluid_weight(H, k_points, weights, delta, temperature=0.1)
print("Superfluid tensor:", result.tensor)

# Decomposed response
components = superfluid_weight_components(H, k_points, weights, delta, temperature=0.1)
print("Conventional:", components.conventional)
print("Geometric:", components.geometric)

# Quantum geometry
from quant_met.decorated_graphene import decorated_graphene_flat_band_geometry
flat = decorated_graphene_flat_band_geometry(k_points, weights)
print("Flat band index:", flat.band_index)
print("Quantum metric:", flat.metric)
print("Berry curvature:", flat.berry_curvature)
```

### Low-level C++ core (`quant_met.core`)

```python
from quant_met import core

# Self-consistent gap equation
result = core.self_consistency_loop(
    h_k,            # list of H(k) matrices
    h_q_minus_k,    # list of H(q-k) matrices
    weights,        # k-point weights
    hubbard_int,    # interaction strength per orbital
    beta,           # inverse temperature
    epsilon=1e-4,   # convergence tolerance
    max_iter=2000,
    delta_init=None, # random initial gap if None
    mixing=0.2,
)
```

## Models

### Square lattice

Single-orbital model with nearest-neighbor hopping:

```
H(k) = 2t [cos(2πkx) + cos(2πky)]
```

### Decorated graphene

Three-orbital model `(A, B, D)` where D is an additional site at the A position:

```
H_AB(k) = t [1 + exp(-2πi kx) + exp(-2πi ky)]
H_AD    = V
H_DA    = V
```

The zero band has eigenvector `(0, V/E, -f/E)` with `E = sqrt(V² + |f|²)`, giving an exactly flat band.

## Running tests

```bash
# Python tests
uv run --with pytest python -m pytest -q

# C++ tests (requires QUANT_MET_BUILD_TESTS=ON)
cd build && ctest
```

## Code quality

```bash
just qa          # Run lint, type check, and tests
just lint        # Run ruff linter
just format      # Format with ruff
just type        # Type check with ty
```

## CI/CD

GitHub Actions workflows build and test on:
- Linux (Ubuntu)
- macOS (Intel and ARM)
- Windows

See `.github/workflows/` for details.

## References

- Bardeen, Cooper, Schrieffer (1957) — BCS theory
- Peotta & Törmä (2015) — Superfluidity in flat bands
- Julku et al. (2016) — Quantum geometry and superfluid weight

## License

See the repository for license information.
