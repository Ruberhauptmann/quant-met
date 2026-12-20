#pragma once

#include <Eigen/Dense>

#include <functional>
#include <vector>

namespace bdg {

using Matrix = Eigen::MatrixXcd;
using KPoint = Eigen::Vector3d;
using Hamiltonian = std::function<Matrix(const KPoint&)>;
using Derivative = std::function<Matrix(const KPoint&, int)>;

// Momenta and derivatives use reduced coordinates. Superfluid weight is the
// curvature of Omega(Delta,q)-Omega(0,q), with normalized k-point weights.
// The component split uses normal-state intraband versus interband hole-current
// matrix elements; at T=0 its response coefficients use a beta=1e6 limit.
// Hamiltonians and derivatives are supplied by the caller, so this core does
// not depend on a particular lattice or orbital basis.

struct SuperfluidWeightResult {
    Eigen::Matrix2d tensor;
    double grand_potential;
    double q_step;
    bool richardson;
};

struct SuperfluidWeightComponentsResult {
    Eigen::Matrix2d total;
    Eigen::Matrix2d conventional;
    Eigen::Matrix2d geometric;
    double response_step;
};

struct QuantumGeometryResult {
    int band_index;
    Eigen::Matrix2cd qgt;
    Eigen::Matrix2d metric;
    Eigen::Matrix2d berry_curvature;
    std::vector<Eigen::Matrix2cd> qgt_k;
    Eigen::MatrixXd energies;
};

struct FlatBandGeometryResult {
    int band_index;
    double flatness;
    double mean_energy;
    Eigen::Matrix2cd qgt;
    Eigen::Matrix2d metric;
    Eigen::Matrix2d berry_curvature;
    std::vector<Eigen::Matrix2cd> qgt_k;
    Eigen::MatrixXd energies;
};

SuperfluidWeightResult superfluid_weight(
    const Hamiltonian& hamiltonian,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXcd& delta_orbital_basis,
    double temperature = 0.0,
    double q_step = 0.005,
    bool richardson = true);

// Self-consistent superfluid weight: solves the gap equation at each pairing
// momentum q, then computes the curvature of Omega(Delta(q), q) - Omega(0, 0).
// Unlike superfluid_weight, the gap Delta adjusts self-consistently with q.
SuperfluidWeightResult superfluid_weight_self_consistent(
    const Hamiltonian& hamiltonian,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXd& hubbard_int_orbital_basis,
    double temperature = 0.0,
    double q_step = 0.005,
    bool richardson = true,
    double epsilon = 1e-4,
    int max_iter = 2000,
    double mixing = 0.2);

SuperfluidWeightComponentsResult superfluid_weight_components(
    const Hamiltonian& hamiltonian,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXcd& delta_orbital_basis,
    double temperature = 0.0,
    double response_step = 2e-4,
    double degeneracy_tol = 1e-10);

QuantumGeometryResult quantum_geometry(
    const Hamiltonian& hamiltonian,
    const Derivative& derivative,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    int band_index = 1,
    double degeneracy_tol = 1e-8);

FlatBandGeometryResult flat_band_geometry(
    const Hamiltonian& hamiltonian,
    const Derivative& derivative,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    double flatness_tol = 1e-8,
    double degeneracy_tol = 1e-8);

} // namespace bdg
