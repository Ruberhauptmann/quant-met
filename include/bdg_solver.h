#pragma once

#include <Eigen/Dense>

#include <array>
#include <functional>
#include <vector>

using BdgMatrix = Eigen::MatrixXcd;
using BdgVector = Eigen::VectorXcd;
using KPoint = std::array<double, 3>;

// Pairing form factor f(k). For s-wave, return 1.0. For d-wave on a square
// lattice, return cos(2*pi*kx) - cos(2*pi*ky). The pairing term in the BdG
// Hamiltonian is delta[i] * f(k).
using FormFactor = std::function<std::complex<double>(const KPoint&)>;

// Calculate one gap-equation iteration. h_k[k] is H(k), h_q_minus_k[k] is
// H(q-k), and weights contains the corresponding k-point weights.
// k_points contains the reduced coordinates for each k-point.
// form_factor optionally modifies the pairing (default: s-wave, f=1).
BdgVector gap_equation(
    const std::vector<BdgMatrix>& h_k,
    const std::vector<BdgMatrix>& h_q_minus_k,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXd& hubbard_int_orbital_basis,
    const BdgVector& delta_orbital_basis,
    double beta,
    const std::vector<KPoint>& k_points = {},
    const FormFactor& form_factor = nullptr);

// Solve the gap equation self-consistently. An empty delta_init requests a
// random initial gap, as in the Python implementation. Throws std::runtime_error
// if max_iter iterations are not enough to reach epsilon.
// k_points contains the reduced coordinates for each k-point.
// form_factor optionally modifies the pairing (default: s-wave, f=1).
BdgVector self_consistency_loop(
    const std::vector<BdgMatrix>& h_k,
    const std::vector<BdgMatrix>& h_q_minus_k,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXd& hubbard_int_orbital_basis,
    double beta,
    double epsilon,
    int max_iter,
    const BdgVector& delta_init,
    double mixing = 0.2,
    const std::vector<KPoint>& k_points = {},
    const FormFactor& form_factor = nullptr);

// Small three-orbital example retaining the original no-argument binding.
BdgVector gap_equation();
