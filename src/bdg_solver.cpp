#include "bdg_solver.h"

#include <Eigen/Eigenvalues>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using Matrix = Eigen::MatrixXcd;
using Vector = Eigen::VectorXcd;

void validate_problem(
    const std::vector<Matrix>& h_k,
    const std::vector<Matrix>& h_q_minus_k,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXd& hubbard_int_orbital_basis,
    const Vector& delta_orbital_basis,
    double beta) {
    if (h_k.empty()) {
        throw std::invalid_argument("The k-point list must not be empty.");
    }
    if (h_k.size() != h_q_minus_k.size() || h_k.size() != static_cast<std::size_t>(weights.size())) {
        throw std::invalid_argument("h_k, h_q_minus_k, and weights must have the same length.");
    }

    const auto n_orbitals = h_k.front().rows();
    if (n_orbitals <= 0 || h_k.front().cols() != n_orbitals) {
        throw std::invalid_argument("Hamiltonian matrices must be non-empty and square.");
    }
    for (std::size_t k = 0; k < h_k.size(); ++k) {
        if (h_k[k].rows() != n_orbitals || h_k[k].cols() != n_orbitals ||
            h_q_minus_k[k].rows() != n_orbitals || h_q_minus_k[k].cols() != n_orbitals) {
            throw std::invalid_argument("All Hamiltonian matrices must have the same square shape.");
        }
    }
    if (hubbard_int_orbital_basis.size() != n_orbitals || delta_orbital_basis.size() != n_orbitals) {
        throw std::invalid_argument("Interaction and gap vectors must match the orbital dimension.");
    }
    if (std::isnan(beta) || beta <= 0.0) {
        throw std::invalid_argument("beta must be positive or positive infinity.");
    }
}

double fermi_dirac(double energy, double beta) {
    if (std::isinf(beta)) {
        return energy < 0.0 ? 1.0 : 0.0;
    }

    // This form avoids overflow for large positive or negative beta * energy.
    const double x = beta * energy;
    if (x >= 0.0) {
        const double exp_minus_x = std::exp(-x);
        return exp_minus_x / (1.0 + exp_minus_x);
    }
    const double exp_x = std::exp(x);
    return 1.0 / (1.0 + exp_x);
}

Matrix make_bdg_hamiltonian(
    const Matrix& h_k,
    const Matrix& h_q_minus_k,
    const Vector& delta,
    std::complex<double> form_factor_value = {1.0, 0.0}) {
    const auto n = delta.size();
    Matrix bdg = Matrix::Zero(2 * n, 2 * n);
    bdg.topLeftCorner(n, n) = h_k;
    bdg.bottomRightCorner(n, n) = -h_q_minus_k.conjugate();

    for (Eigen::Index i = 0; i < n; ++i) {
        const auto pairing = delta[i] * form_factor_value;
        bdg(n + i, i) = pairing;
        bdg(i, n + i) = std::conj(pairing);
    }
    return bdg;
}

Vector compute_gap_equation(
    const std::vector<Matrix>& h_k,
    const std::vector<Matrix>& h_q_minus_k,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXd& hubbard_int_orbital_basis,
    const Vector& delta_orbital_basis,
    double beta,
    const std::vector<KPoint>& k_points,
    const FormFactor& form_factor) {
    const auto n = delta_orbital_basis.size();
    std::vector<std::complex<double>> sums(static_cast<std::size_t>(n), {0.0, 0.0});

    const bool use_form_factor = form_factor && k_points.size() == h_k.size();

    for (std::size_t k = 0; k < h_k.size(); ++k) {
        std::complex<double> ff_value{1.0, 0.0};
        if (use_form_factor) {
            ff_value = form_factor(k_points[k]);
        }
        const auto bdg = make_bdg_hamiltonian(h_k[k], h_q_minus_k[k], delta_orbital_basis, ff_value);
        Eigen::SelfAdjointEigenSolver<Matrix> solver(bdg);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("BdG Hamiltonian diagonalization failed.");
        }

        const auto& energies = solver.eigenvalues();
        const auto& wavefunctions = solver.eigenvectors();
        const std::complex<double> ff_conj = std::conj(ff_value);
        for (Eigen::Index i = 0; i < n; ++i) {
            for (Eigen::Index j = 0; j < 2 * n; ++j) {
                sums[static_cast<std::size_t>(i)] +=
                    ff_conj * std::conj(wavefunctions(i, j)) * wavefunctions(i + n, j) *
                    fermi_dirac(energies[j], beta) * weights[static_cast<Eigen::Index>(k)];
            }
        }
    }

    Vector new_delta(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        new_delta[i] = std::conj(-hubbard_int_orbital_basis[i] * sums[static_cast<std::size_t>(i)]);
    }

    // Remove the global phase using the largest gap component, as in Python.
    Eigen::Index largest = 0;
    double largest_abs = -1.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double magnitude = std::abs(new_delta[i]);
        if (magnitude > largest_abs) {
            largest_abs = magnitude;
            largest = i;
        }
    }
    if (largest_abs > 0.0) {
        new_delta *= std::exp(std::complex<double>(0.0, -std::arg(new_delta[largest])));
    }
    return new_delta;
}

bool converged(const Vector& old_delta, const Vector& new_delta, double epsilon) {
    for (Eigen::Index i = 0; i < old_delta.size(); ++i) {
        const double tolerance = 1e-10 + epsilon * std::abs(new_delta[i]);
        if (!(std::abs(old_delta[i] - new_delta[i]) <= tolerance)) {
            return false;
        }
    }
    return true;
}

Vector random_initial_gap(Eigen::Index n) {
    std::random_device random_device;
    std::mt19937 generator(random_device());
    std::uniform_real_distribution<double> distribution(-1.0, -0.8);
    Vector delta(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        delta[i] = {distribution(generator), distribution(generator)};
    }
    return delta;
}

Matrix evaluate_tight_binding(
    const std::vector<std::array<long, 3>>& lattice_vectors,
    const std::vector<Matrix>& hoppings,
    const std::array<double, 3>& k) {
    const auto n = hoppings.front().rows();
    Matrix result = Matrix::Zero(n, n);
    constexpr double pi = 3.141592653589793238462643383279502884;
    for (std::size_t r = 0; r < lattice_vectors.size(); ++r) {
        double k_dot_r = 0.0;
        for (int d = 0; d < 3; ++d) {
            k_dot_r += k[static_cast<std::size_t>(d)] * static_cast<double>(lattice_vectors[r][d]);
        }
        result += hoppings[r] * std::exp(std::complex<double>(0.0, 2.0 * pi * k_dot_r));
    }
    return result;
}

} // namespace

BdgVector gap_equation(
    const std::vector<BdgMatrix>& h_k,
    const std::vector<BdgMatrix>& h_q_minus_k,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXd& hubbard_int_orbital_basis,
    const BdgVector& delta_orbital_basis,
    double beta,
    const std::vector<KPoint>& k_points,
    const FormFactor& form_factor) {
    validate_problem(h_k, h_q_minus_k, weights, hubbard_int_orbital_basis, delta_orbital_basis, beta);
    return compute_gap_equation(
        h_k, h_q_minus_k, weights, hubbard_int_orbital_basis,
        delta_orbital_basis, beta, k_points, form_factor);
}

BdgVector self_consistency_loop(
    const std::vector<BdgMatrix>& h_k,
    const std::vector<BdgMatrix>& h_q_minus_k,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXd& hubbard_int_orbital_basis,
    double beta,
    double epsilon,
    int max_iter,
    const BdgVector& delta_init,
    double mixing,
    const std::vector<KPoint>& k_points,
    const FormFactor& form_factor) {
    if (std::isnan(epsilon) || epsilon < 0.0) {
        throw std::invalid_argument("epsilon must be non-negative.");
    }
    if (max_iter <= 0) {
        throw std::invalid_argument("max_iter must be positive.");
    }
    if (std::isnan(mixing) || mixing <= 0.0 || mixing > 1.0) {
        throw std::invalid_argument("mixing must be in the interval (0, 1].");
    }

    Vector delta = delta_init;
    if (delta.size() == 0) {
        if (h_k.empty() || h_k.front().rows() <= 0) {
            throw std::invalid_argument("The k-point list must not be empty.");
        }
        delta = random_initial_gap(h_k.front().rows());
    }
    validate_problem(h_k, h_q_minus_k, weights, hubbard_int_orbital_basis, delta, beta);

    for (int iteration = 0; iteration < max_iter; ++iteration) {
        const auto new_gap = compute_gap_equation(
            h_k, h_q_minus_k, weights, hubbard_int_orbital_basis,
            delta, beta, k_points, form_factor);
        if (converged(delta, new_gap, epsilon)) {
            return new_gap;
        }
        delta = mixing * new_gap + (1.0 - mixing) * delta;
    }
    throw std::runtime_error("Maximum number of iterations reached.");
}

BdgVector gap_equation() {
    const std::vector<std::array<long, 3>> lattice_vectors = {
        {0, 0, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}};

    std::vector<Matrix> hoppings;
    hoppings.reserve(lattice_vectors.size());
    for (const auto& r : lattice_vectors) {
        Matrix hopping = Matrix::Zero(3, 3);
        if (r == std::array<long, 3>{0, 0, 0}) {
            hopping(0, 0) = 0.5;
            hopping(1, 1) = 0.0;
            hopping(2, 2) = -0.5;
        } else {
            hopping(0, 0) = -1.0;
            hopping(1, 1) = -1.2;
            hopping(2, 2) = -0.8;
            hopping(0, 1) = 0.1;
            hopping(1, 0) = 0.1;
        }
        hoppings.push_back(std::move(hopping));
    }

    constexpr int nk = 4;
    std::vector<Matrix> h_k;
    std::vector<Matrix> h_q_minus_k;
    h_k.reserve(nk * nk);
    h_q_minus_k.reserve(nk * nk);
    for (int i = 0; i < nk; ++i) {
        for (int j = 0; j < nk; ++j) {
            const std::array<double, 3> k = {
                (static_cast<double>(i) + 0.5) / nk - 0.5,
                (static_cast<double>(j) + 0.5) / nk - 0.5,
                0.0};
            const std::array<double, 3> minus_k = {-k[0], -k[1], -k[2]};
            h_k.push_back(evaluate_tight_binding(lattice_vectors, hoppings, k));
            h_q_minus_k.push_back(evaluate_tight_binding(lattice_vectors, hoppings, minus_k));
        }
    }

    Eigen::VectorXd weights = Eigen::VectorXd::Constant(nk * nk, 1.0 / (nk * nk));
    const auto hubbard = Eigen::VectorXd::Constant(3, 2.0);
    const auto initial_gap = BdgVector::Constant(3, 0.1);
    return self_consistency_loop(
        h_k, h_q_minus_k, weights, hubbard, 20.0, 1e-5, 1000, initial_gap, 0.2);
}
