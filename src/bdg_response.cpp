#include "bdg_response.h"

#include "bdg_solver.h"

#include <Eigen/Eigenvalues>

#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bdg {
namespace {

using Matrix = Eigen::MatrixXcd;
using Vector = Eigen::VectorXcd;
using Matrix2 = Eigen::Matrix2d;
using Matrix2c = Eigen::Matrix2cd;

std::vector<KPoint> read_k_points(const Eigen::MatrixXd& k_points) {
    if (k_points.rows() == 0 || k_points.cols() != 3) {
        throw std::invalid_argument("k_points must have shape (number_of_k_points, 3)");
    }
    std::vector<KPoint> result;
    result.reserve(k_points.rows());
    for (Eigen::Index i = 0; i < k_points.rows(); ++i) {
        result.emplace_back(k_points(i, 0), k_points(i, 1), k_points(i, 2));
    }
    return result;
}

Eigen::VectorXd normalized_weights(const Eigen::VectorXd& weights, Eigen::Index n_k) {
    if (weights.size() != n_k) {
        throw std::invalid_argument("weights must have one entry per k-point");
    }
    double sum = 0.0;
    for (Eigen::Index i = 0; i < weights.size(); ++i) {
        if (!std::isfinite(weights[i]) || weights[i] < 0.0) {
            throw std::invalid_argument("weights must be finite and non-negative");
        }
        sum += weights[i];
    }
    if (!(sum > 0.0)) {
        throw std::invalid_argument("weights must have a positive sum");
    }
    return weights / sum;
}

double beta_from_temperature(double temperature, bool response = false) {
    if (!std::isfinite(temperature) || temperature < 0.0) {
        throw std::invalid_argument("temperature must be finite and non-negative");
    }
    if (temperature == 0.0) {
        return response ? 1e6 : std::numeric_limits<double>::infinity();
    }
    return 1.0 / temperature;
}

Matrix evaluate_hamiltonian(const Hamiltonian& hamiltonian, const KPoint& k) {
    if (!hamiltonian) {
        throw std::invalid_argument("hamiltonian callback must be callable");
    }
    Matrix result = hamiltonian(k);
    if (result.rows() == 0 || result.rows() != result.cols()) {
        throw std::invalid_argument("hamiltonian must return a non-empty square matrix");
    }
    return result;
}

Matrix evaluate_derivative(const Derivative& derivative, const KPoint& k, int direction) {
    if (!derivative) {
        throw std::invalid_argument("derivative callback must be callable");
    }
    Matrix result = derivative(k, direction);
    if (result.rows() == 0 || result.rows() != result.cols()) {
        throw std::invalid_argument("derivative must return a non-empty square matrix");
    }
    return result;
}

std::vector<Matrix> evaluate_hamiltonians(
    const Hamiltonian& hamiltonian, const std::vector<KPoint>& points) {
    std::vector<Matrix> result;
    result.reserve(points.size());
    for (const auto& k : points) {
        result.push_back(evaluate_hamiltonian(hamiltonian, k));
    }
    const auto n = result.front().rows();
    for (const auto& h : result) {
        if (h.rows() != n || h.cols() != n) {
            throw std::invalid_argument("all Hamiltonian matrices must have the same square shape");
        }
    }
    return result;
}

std::vector<std::array<Matrix, 2>> evaluate_derivatives(
    const Derivative& derivative,
    const std::vector<KPoint>& points,
    Eigen::Index n) {
    std::vector<std::array<Matrix, 2>> result;
    result.reserve(points.size());
    for (const auto& k : points) {
        std::array<Matrix, 2> derivatives = {
            evaluate_derivative(derivative, k, 0),
            evaluate_derivative(derivative, k, 1)};
        for (const auto& dh : derivatives) {
            if (dh.rows() != n || dh.cols() != n) {
                throw std::invalid_argument("Hamiltonian and derivative dimensions differ");
            }
        }
        result.push_back(std::move(derivatives));
    }
    return result;
}

Matrix bdg_hamiltonian(const Matrix& h_k, const Matrix& h_q_minus_k, const Vector& delta) {
    if (h_k.rows() == 0 || h_k.rows() != h_k.cols() || h_q_minus_k.rows() != h_k.rows() ||
        h_q_minus_k.cols() != h_k.cols() || delta.size() != h_k.rows()) {
        throw std::invalid_argument("inconsistent BdG matrix or gap dimensions");
    }
    const auto n = delta.size();
    Matrix result = Matrix::Zero(2 * n, 2 * n);
    result.topLeftCorner(n, n) = h_k;
    result.bottomRightCorner(n, n) = -h_q_minus_k.conjugate();
    for (Eigen::Index i = 0; i < n; ++i) {
        result(n + i, i) = delta[i];
        result(i, n + i) = std::conj(delta[i]);
    }
    return result;
}

double band_grand_potential(const Eigen::VectorXd& energies, double beta) {
    if (std::isinf(beta)) {
        return -0.5 * energies.cwiseAbs().sum();
    }
    double result = 0.0;
    for (Eigen::Index i = 0; i < energies.size(); ++i) {
        const double x = 0.5 * beta * energies[i];
        result += std::abs(x) + std::log1p(std::exp(-2.0 * std::abs(x)));
    }
    return -result / beta;
}

double raw_grand_potential(
    const Hamiltonian& hamiltonian,
    const std::vector<KPoint>& points,
    const Eigen::VectorXd& weights,
    const Vector& delta,
    double beta,
    const KPoint& q,
    const std::vector<Matrix>& h_k) {
    double total = 0.0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto h_q_minus_k = evaluate_hamiltonian(hamiltonian, q - points[i]);
        Eigen::SelfAdjointEigenSolver<Matrix> solver(
            bdg_hamiltonian(h_k[i], h_q_minus_k, delta));
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("BdG diagonalization failed");
        }
        total += weights[static_cast<Eigen::Index>(i)] * band_grand_potential(solver.eigenvalues(), beta);
    }
    return total;
}

std::complex<double> band_matrix_element(
    const Matrix& eigenvectors, int band, const Matrix& operator_matrix, int other_band) {
    const auto transformed = operator_matrix * eigenvectors.col(other_band);
    std::complex<double> result{0.0, 0.0};
    for (Eigen::Index i = 0; i < eigenvectors.rows(); ++i) {
        result += std::conj(eigenvectors(i, band)) * transformed[i];
    }
    return result;
}

QuantumGeometryResult quantum_geometry_impl(
    const std::vector<Matrix>& h_k,
    const std::vector<std::array<Matrix, 2>>& dh_k,
    const Eigen::VectorXd& weights,
    int band_index,
    double degeneracy_tol) {
    if (h_k.empty() || h_k.size() != dh_k.size()) {
        throw std::invalid_argument("Hamiltonian and derivative lists must be non-empty and equal in length");
    }
    if (!std::isfinite(degeneracy_tol) || degeneracy_tol < 0.0) {
        throw std::invalid_argument("degeneracy_tol must be finite and non-negative");
    }
    const auto n = h_k.front().rows();
    if (n <= 0 || band_index < 0 || band_index >= n) {
        throw std::invalid_argument("invalid orbital or band dimension");
    }
    const auto w = normalized_weights(weights, h_k.size());
    Eigen::MatrixXd energies(h_k.size(), n);
    std::vector<Matrix2c> qgt_k(h_k.size(), Matrix2c::Zero());
    for (std::size_t k_index = 0; k_index < h_k.size(); ++k_index) {
        if (h_k[k_index].rows() != n || h_k[k_index].cols() != n) {
            throw std::invalid_argument("all Hamiltonian matrices must have the same square shape");
        }
        Eigen::SelfAdjointEigenSolver<Matrix> solver(h_k[k_index]);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("normal-state diagonalization failed");
        }
        const auto& energies_k = solver.eigenvalues();
        const auto& eigenvectors = solver.eigenvectors();
        energies.row(static_cast<Eigen::Index>(k_index)) = energies_k.transpose();
        for (int other_band = 0; other_band < n; ++other_band) {
            if (other_band == band_index) {
                continue;
            }
            const double difference = energies_k[band_index] - energies_k[other_band];
            if (std::abs(difference) <= degeneracy_tol) {
                throw std::invalid_argument("Degenerate bands do not have an individual band projector");
            }
            for (int direction_i = 0; direction_i < 2; ++direction_i) {
                const auto left = band_matrix_element(
                    eigenvectors, band_index, dh_k[k_index][direction_i], other_band);
                for (int direction_j = 0; direction_j < 2; ++direction_j) {
                    const auto right = band_matrix_element(
                        eigenvectors, other_band, dh_k[k_index][direction_j], band_index);
                    qgt_k[k_index](direction_i, direction_j) +=
                        left * right / (difference * difference);
                }
            }
        }
    }

    Matrix2c qgt = Matrix2c::Zero();
    for (std::size_t k_index = 0; k_index < h_k.size(); ++k_index) {
        qgt += w[static_cast<Eigen::Index>(k_index)] * qgt_k[k_index];
    }
    Matrix2 metric = qgt.real();
    metric = 0.5 * (metric + metric.transpose()).eval();
    Matrix2 berry = -2.0 * qgt.imag();
    berry = 0.5 * (berry - berry.transpose()).eval();
    return QuantumGeometryResult{band_index, qgt, metric, berry, qgt_k, energies};
}

struct ResponseComponents {
    Matrix2 full;
    Matrix2 conventional;
};

ResponseComponents response_components_impl(
    const Hamiltonian& hamiltonian,
    const std::vector<KPoint>& points,
    const Eigen::VectorXd& weights,
    const std::vector<Matrix>& h_k,
    const Vector& delta,
    double beta,
    double response_step,
    double degeneracy_tol) {
    const auto n = delta.size();
    const auto n_bdg = 2 * n;
    Matrix2 full = Matrix2::Zero();
    Matrix2 conventional = Matrix2::Zero();
    const KPoint zero = KPoint::Zero();

    for (std::size_t k_index = 0; k_index < points.size(); ++k_index) {
        const auto& k = points[k_index];
        const auto bdg_at = [&](const KPoint& q) {
            return bdg_hamiltonian(
                h_k[k_index], evaluate_hamiltonian(hamiltonian, q - k), delta);
        };
        const Matrix h0 = bdg_at(zero);
        Eigen::SelfAdjointEigenSolver<Matrix> solver(h0);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("BdG diagonalization failed");
        }
        const auto energies = solver.eigenvalues();
        const auto eigenvectors = solver.eigenvectors();
        Eigen::VectorXd fermi(n_bdg);
        Eigen::VectorXd first_derivative(n_bdg);
        Eigen::VectorXd second_derivative(n_bdg);
        for (Eigen::Index a = 0; a < n_bdg; ++a) {
            const double x = beta * energies[a];
            if (x >= 0.0) {
                const double exp_negative = std::exp(-x);
                fermi[a] = exp_negative / (1.0 + exp_negative);
            } else {
                const double exp_positive = std::exp(x);
                fermi[a] = 1.0 / (1.0 + exp_positive);
            }
            first_derivative[a] = fermi[a] - 0.5;
            second_derivative[a] = -beta * fermi[a] * (1.0 - fermi[a]);
        }

        std::array<Matrix, 2> first_q_derivative = {Matrix::Zero(n_bdg, n_bdg),
                                                     Matrix::Zero(n_bdg, n_bdg)};
        std::array<std::array<Matrix, 2>, 2> second_q_derivative;
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                second_q_derivative[i][j] = Matrix::Zero(n_bdg, n_bdg);
            }
        }
        for (int direction = 0; direction < 2; ++direction) {
            KPoint displacement = KPoint::Zero();
            displacement[direction] = response_step;
            const auto plus = bdg_at(displacement);
            const auto minus = bdg_at(-displacement);
            first_q_derivative[direction] = (plus - minus) / (2.0 * response_step);
            second_q_derivative[direction][direction] =
                (plus - 2.0 * h0 + minus) / (response_step * response_step);
        }
        const KPoint dx(response_step, 0.0, 0.0);
        const KPoint dy(0.0, response_step, 0.0);
        second_q_derivative[0][1] = second_q_derivative[1][0] =
            (bdg_at(dx + dy) - bdg_at(dx - dy) - bdg_at(-dx + dy) + bdg_at(-dx - dy)) /
            (4.0 * response_step * response_step);

        Eigen::SelfAdjointEigenSolver<Matrix> hole_solver(evaluate_hamiltonian(hamiltonian, -k));
        if (hole_solver.info() != Eigen::Success) {
            throw std::runtime_error("normal-state hole diagonalization failed");
        }
        const auto hole_eigenvectors = hole_solver.eigenvectors();
        const auto to_hole_band = [&](const Matrix& matrix) {
            return hole_eigenvectors.transpose() * matrix.bottomRightCorner(n, n) *
                   hole_eigenvectors.conjugate();
        };
        const auto hole_to_nambu = [&](const Matrix& matrix) {
            Matrix result = Matrix::Zero(n_bdg, n_bdg);
            result.bottomRightCorner(n, n) =
                hole_eigenvectors.conjugate() * matrix * hole_eigenvectors.transpose();
            return result;
        };
        const auto to_bdg = [&](const Matrix& matrix) {
            return eigenvectors.adjoint() * matrix * eigenvectors;
        };

        std::array<Matrix, 2> hole_a;
        std::array<Matrix, 2> diagonal_a;
        std::array<Matrix, 2> full_a;
        std::array<Matrix, 2> diagonal_a_bdg;
        std::array<std::array<Matrix, 2>, 2> hole_b;
        std::array<std::array<Matrix, 2>, 2> diagonal_b;
        std::array<std::array<Matrix, 2>, 2> full_b;
        std::array<std::array<Matrix, 2>, 2> diagonal_b_bdg;
        for (int i = 0; i < 2; ++i) {
            hole_a[i] = to_hole_band(first_q_derivative[i]);
            diagonal_a[i] = hole_a[i].diagonal().asDiagonal();
            full_a[i] = to_bdg(first_q_derivative[i]);
            diagonal_a_bdg[i] = to_bdg(hole_to_nambu(diagonal_a[i]));
            for (int j = 0; j < 2; ++j) {
                hole_b[i][j] = to_hole_band(second_q_derivative[i][j]);
                diagonal_b[i][j] = hole_b[i][j].diagonal().asDiagonal();
                full_b[i][j] = to_bdg(second_q_derivative[i][j]);
                diagonal_b_bdg[i][j] = to_bdg(hole_to_nambu(diagonal_b[i][j]));
            }
        }

        Eigen::MatrixXd coefficients = Eigen::MatrixXd::Zero(n_bdg, n_bdg);
        for (Eigen::Index a = 0; a < n_bdg; ++a) {
            for (Eigen::Index b = 0; b < n_bdg; ++b) {
                if (a == b) {
                    continue;
                }
                const double difference = energies[a] - energies[b];
                if (std::abs(difference) > degeneracy_tol) {
                    coefficients(a, b) = (fermi[a] - fermi[b]) / difference;
                } else {
                    const double mean_energy = 0.5 * (energies[a] + energies[b]);
                    const double x = beta * mean_energy;
                    double mean_fermi = 0.0;
                    if (x >= 0.0) {
                        const double exp_negative = std::exp(-x);
                        mean_fermi = exp_negative / (1.0 + exp_negative);
                    } else {
                        const double exp_positive = std::exp(x);
                        mean_fermi = 1.0 / (1.0 + exp_positive);
                    }
                    coefficients(a, b) = -beta * mean_fermi * (1.0 - mean_fermi);
                }
            }
        }

        const auto linear_response = [&](const Matrix& matrix) {
            double result = 0.0;
            for (Eigen::Index a = 0; a < n_bdg; ++a) {
                result += first_derivative[a] * matrix(a, a).real();
            }
            return result;
        };
        const auto quadratic_response = [&](const Matrix& left, const Matrix& right) {
            double diagonal = 0.0;
            for (Eigen::Index a = 0; a < n_bdg; ++a) {
                diagonal += second_derivative[a] * left(a, a).real() * right(a, a).real();
            }
            const auto interband =
                (coefficients.array() * left.array() * right.transpose().array()).sum() +
                (coefficients.array() * right.array() * left.transpose().array()).sum();
            return diagonal + 0.5 * interband.real();
        };

        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                full(i, j) += weights[static_cast<Eigen::Index>(k_index)] *
                              (quadratic_response(full_a[i], full_a[j]) +
                               linear_response(full_b[i][j]));
                conventional(i, j) += weights[static_cast<Eigen::Index>(k_index)] *
                                      (quadratic_response(diagonal_a_bdg[i], diagonal_a_bdg[j]) +
                                       linear_response(diagonal_b_bdg[i][j]));
            }
        }
    }
    full = 0.5 * (full + full.transpose()).eval();
    conventional = 0.5 * (conventional + conventional.transpose()).eval();
    return ResponseComponents{full, conventional};
}

} // namespace

SuperfluidWeightResult superfluid_weight(
    const Hamiltonian& hamiltonian,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXcd& delta_orbital_basis,
    double temperature,
    double q_step,
    bool richardson) {
    if (!std::isfinite(q_step) || q_step <= 0.0) {
        throw std::invalid_argument("q_step must be finite and positive");
    }
    const auto points = read_k_points(k_points);
    const auto w = normalized_weights(weights, points.size());
    const auto beta = beta_from_temperature(temperature);
    if (delta_orbital_basis.size() == 0) {
        throw std::invalid_argument("delta_orbital_basis must not be empty");
    }
    const auto h_k = evaluate_hamiltonians(hamiltonian, points);
    if (delta_orbital_basis.size() != h_k.front().rows()) {
        throw std::invalid_argument("gap vector and Hamiltonian dimensions differ");
    }
    const auto normal_delta = Vector::Zero(delta_orbital_basis.size());
    const KPoint zero = KPoint::Zero();
    const auto condensation_potential = [&](const KPoint& q) {
        return raw_grand_potential(hamiltonian, points, w, delta_orbital_basis, beta, q, h_k) -
               raw_grand_potential(hamiltonian, points, w, normal_delta, beta, q, h_k);
    };
    const double potential_zero = condensation_potential(zero);
    const auto central_tensor = [&](double step) {
        Matrix2 result = Matrix2::Zero();
        for (int direction = 0; direction < 2; ++direction) {
            KPoint displacement = KPoint::Zero();
            displacement[direction] = step;
            result(direction, direction) =
                (condensation_potential(displacement) - 2.0 * potential_zero +
                 condensation_potential(-displacement)) /
                (step * step);
        }
        const KPoint dx(step, 0.0, 0.0);
        const KPoint dy(0.0, step, 0.0);
        const double mixed =
            (condensation_potential(dx + dy) - condensation_potential(dx - dy) -
             condensation_potential(-dx + dy) + condensation_potential(-dx - dy)) /
            (4.0 * step * step);
        result(0, 1) = mixed;
        result(1, 0) = mixed;
        return result;
    };
    auto tensor = central_tensor(q_step);
    if (richardson) {
        const auto fine = central_tensor(0.5 * q_step);
        tensor = (4.0 * fine - tensor) / 3.0;
    }
    tensor = 0.5 * (tensor + tensor.transpose()).eval();
    return SuperfluidWeightResult{tensor, potential_zero, q_step, richardson};
}

SuperfluidWeightResult superfluid_weight_self_consistent(
    const Hamiltonian& hamiltonian,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXd& hubbard_int_orbital_basis,
    double temperature,
    double q_step,
    bool richardson,
    double epsilon,
    int max_iter,
    double mixing) {
    if (!std::isfinite(q_step) || q_step <= 0.0) {
        throw std::invalid_argument("q_step must be finite and positive");
    }
    if (!std::isfinite(epsilon) || epsilon < 0.0) {
        throw std::invalid_argument("epsilon must be finite and non-negative");
    }
    if (max_iter <= 0) {
        throw std::invalid_argument("max_iter must be positive");
    }
    if (!std::isfinite(mixing) || mixing <= 0.0 || mixing > 1.0) {
        throw std::invalid_argument("mixing must be in the interval (0, 1]");
    }
    const auto points = read_k_points(k_points);
    const auto w = normalized_weights(weights, points.size());
    const auto beta = beta_from_temperature(temperature);
    if (hubbard_int_orbital_basis.size() == 0) {
        throw std::invalid_argument("hubbard_int_orbital_basis must not be empty");
    }
    const auto h_k = evaluate_hamiltonians(hamiltonian, points);
    const auto n = h_k.front().rows();
    if (hubbard_int_orbital_basis.size() != n) {
        throw std::invalid_argument("interaction vector and Hamiltonian dimensions differ");
    }

    // Precompute H(k) for all k-points (same for all q)
    std::vector<BdgMatrix> h_k_vec;
    h_k_vec.reserve(points.size());
    for (const auto& h : h_k) {
        h_k_vec.push_back(h);
    }

    const KPoint zero = KPoint::Zero();
    const auto normal_delta = Vector::Zero(n);

    // Solve gap equation at a given q and return the self-consistent gap
    const auto solve_gap_at_q = [&](const KPoint& q) -> Vector {
        // Build H(q-k) for all k-points
        std::vector<BdgMatrix> h_q_minus_k;
        h_q_minus_k.reserve(points.size());
        for (const auto& k : points) {
            h_q_minus_k.push_back(evaluate_hamiltonian(hamiltonian, q - k));
        }
        Eigen::VectorXd weights_eigen = w;
        // Initial guess: small random gap
        Vector delta_init(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            delta_init[i] = {0.1, 0.05};
        }
        try {
            return self_consistency_loop(
                h_k_vec, h_q_minus_k, weights_eigen, hubbard_int_orbital_basis,
                beta, epsilon, max_iter, delta_init, mixing);
        } catch (const std::runtime_error&) {
            // Did not converge — return zero gap (normal state)
            return Vector::Zero(n);
        }
    };

    // Compute condensation grand potential at q with self-consistent gap
    const auto condensation_potential = [&](const KPoint& q) -> double {
        const auto delta_q = solve_gap_at_q(q);
        const auto h_q_minus_k = [&]() {
            std::vector<Matrix> result;
            result.reserve(points.size());
            for (const auto& k : points) {
                result.push_back(evaluate_hamiltonian(hamiltonian, q - k));
            }
            return result;
        }();
        // Grand potential with self-consistent gap
        double omega_sc = 0.0;
        for (std::size_t i = 0; i < points.size(); ++i) {
            Eigen::SelfAdjointEigenSolver<Matrix> solver(
                bdg_hamiltonian(h_k[i], h_q_minus_k[i], delta_q));
            if (solver.info() != Eigen::Success) {
                throw std::runtime_error("BdG diagonalization failed");
            }
            omega_sc += w[static_cast<Eigen::Index>(i)] *
                        band_grand_potential(solver.eigenvalues(), beta);
        }
        // Grand potential with zero gap (normal state) at same q
        double omega_normal = 0.0;
        for (std::size_t i = 0; i < points.size(); ++i) {
            Eigen::SelfAdjointEigenSolver<Matrix> solver(
                bdg_hamiltonian(h_k[i], h_q_minus_k[i], normal_delta));
            if (solver.info() != Eigen::Success) {
                throw std::runtime_error("BdG diagonalization failed");
            }
            omega_normal += w[static_cast<Eigen::Index>(i)] *
                            band_grand_potential(solver.eigenvalues(), beta);
        }
        return omega_sc - omega_normal;
    };

    const double potential_zero = condensation_potential(zero);
    const auto central_tensor = [&](double step) {
        Matrix2 result = Matrix2::Zero();
        for (int direction = 0; direction < 2; ++direction) {
            KPoint displacement = KPoint::Zero();
            displacement[direction] = step;
            result(direction, direction) =
                (condensation_potential(displacement) - 2.0 * potential_zero +
                 condensation_potential(-displacement)) /
                (step * step);
        }
        const KPoint dx(step, 0.0, 0.0);
        const KPoint dy(0.0, step, 0.0);
        const double mixed =
            (condensation_potential(dx + dy) - condensation_potential(dx - dy) -
             condensation_potential(-dx + dy) + condensation_potential(-dx - dy)) /
            (4.0 * step * step);
        result(0, 1) = mixed;
        result(1, 0) = mixed;
        return result;
    };
    auto tensor = central_tensor(q_step);
    if (richardson) {
        const auto fine = central_tensor(0.5 * q_step);
        tensor = (4.0 * fine - tensor) / 3.0;
    }
    tensor = 0.5 * (tensor + tensor.transpose()).eval();
    return SuperfluidWeightResult{tensor, potential_zero, q_step, richardson};
}

QuantumGeometryResult quantum_geometry(
    const Hamiltonian& hamiltonian,
    const Derivative& derivative,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    int band_index,
    double degeneracy_tol) {
    const auto points = read_k_points(k_points);
    const auto h_k = evaluate_hamiltonians(hamiltonian, points);
    const auto dh_k = evaluate_derivatives(derivative, points, h_k.front().rows());
    return quantum_geometry_impl(h_k, dh_k, weights, band_index, degeneracy_tol);
}

FlatBandGeometryResult flat_band_geometry(
    const Hamiltonian& hamiltonian,
    const Derivative& derivative,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    double flatness_tol,
    double degeneracy_tol) {
    if (!std::isfinite(flatness_tol) || flatness_tol < 0.0) {
        throw std::invalid_argument("flatness_tol must be finite and non-negative");
    }
    if (!std::isfinite(degeneracy_tol) || degeneracy_tol < 0.0) {
        throw std::invalid_argument("degeneracy_tol must be finite and non-negative");
    }
    const auto points = read_k_points(k_points);
    const auto w = normalized_weights(weights, points.size());
    const auto h_k = evaluate_hamiltonians(hamiltonian, points);
    const auto dh_k = evaluate_derivatives(derivative, points, h_k.front().rows());
    const auto n = h_k.front().rows();
    Eigen::MatrixXd energies(points.size(), n);
    for (std::size_t i = 0; i < points.size(); ++i) {
        Eigen::SelfAdjointEigenSolver<Matrix> solver(h_k[i]);
        if (solver.info() != Eigen::Success) {
            throw std::runtime_error("normal-state diagonalization failed");
        }
        energies.row(static_cast<Eigen::Index>(i)) = solver.eigenvalues().transpose();
    }
    Eigen::VectorXd ranges = Eigen::VectorXd::Zero(n);
    for (Eigen::Index band = 0; band < n; ++band) {
        ranges[band] = energies.col(band).maxCoeff() - energies.col(band).minCoeff();
    }
    Eigen::Index band_index = 0;
    ranges.minCoeff(&band_index);
    const double flatness = ranges[band_index];
    if (flatness > flatness_tol) {
        throw std::runtime_error("the flattest band is not flat within the requested tolerance");
    }
    const auto geometry = quantum_geometry_impl(
        h_k, dh_k, w, static_cast<int>(band_index), degeneracy_tol);
    const double mean_energy = (w.array() * energies.col(band_index).array()).sum();
    return FlatBandGeometryResult{
        static_cast<int>(band_index), flatness, mean_energy, geometry.qgt,
        geometry.metric, geometry.berry_curvature, geometry.qgt_k, energies};
}

SuperfluidWeightComponentsResult superfluid_weight_components(
    const Hamiltonian& hamiltonian,
    const Eigen::MatrixXd& k_points,
    const Eigen::VectorXd& weights,
    const Eigen::VectorXcd& delta_orbital_basis,
    double temperature,
    double response_step,
    double degeneracy_tol) {
    if (!std::isfinite(response_step) || response_step <= 0.0) {
        throw std::invalid_argument("response_step must be finite and positive");
    }
    if (!std::isfinite(degeneracy_tol) || degeneracy_tol < 0.0) {
        throw std::invalid_argument("degeneracy_tol must be finite and non-negative");
    }
    const auto points = read_k_points(k_points);
    const auto w = normalized_weights(weights, points.size());
    if (delta_orbital_basis.size() == 0) {
        throw std::invalid_argument("delta_orbital_basis must not be empty");
    }
    const auto h_k = evaluate_hamiltonians(hamiltonian, points);
    if (delta_orbital_basis.size() != h_k.front().rows()) {
        throw std::invalid_argument("gap vector and Hamiltonian dimensions differ");
    }
    const auto beta = beta_from_temperature(temperature, true);
    const auto paired = response_components_impl(
        hamiltonian, points, w, h_k, delta_orbital_basis, beta, response_step, degeneracy_tol);
    const auto normal = response_components_impl(
        hamiltonian, points, w, h_k, Vector::Zero(delta_orbital_basis.size()), beta,
        response_step, degeneracy_tol);
    Matrix2 total = paired.full - normal.full;
    Matrix2 conventional = paired.conventional - normal.conventional;
    Matrix2 geometric = total - conventional;
    total = 0.5 * (total + total.transpose()).eval();
    conventional = 0.5 * (conventional + conventional.transpose()).eval();
    geometric = 0.5 * (geometric + geometric.transpose()).eval();
    return SuperfluidWeightComponentsResult{total, conventional, geometric, response_step};
}

} // namespace bdg
