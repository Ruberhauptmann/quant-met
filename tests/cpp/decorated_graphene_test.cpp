#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include "bdg_response.h"
#include "lattice_models.h"
#include "test_utils.h"

namespace {

using quant_met_test::expect;
using quant_met_test::expect_matrix_near;
using quant_met_test::expect_near;
using quant_met_test::expect_throw;
using quant_met_test::monkhorst_pack_2d;
using quant_met_test::run_test;
namespace models = quant_met_test::models;

bdg::Hamiltonian hamiltonian_callback(const models::DecoratedGrapheneParams& params) {
    return [params](const models::KPoint& k) {
        return models::decorated_graphene_hamiltonian(k, params);
    };
}

bdg::Derivative derivative_callback(const models::DecoratedGrapheneParams& params) {
    return [params](const models::KPoint& k, int direction) {
        return models::decorated_graphene_derivative(k, direction, params.hopping);
    };
}

void spectrum_and_derivative() {
    const models::DecoratedGrapheneParams params{1.2, 0.8, 0.3};
    const std::array<models::KPoint, 4> points = {
        models::KPoint(0.13, 0.27, 0.0), models::KPoint(0.0, 0.0, 0.0),
        models::KPoint(1.0 / 3.0, 2.0 / 3.0, 0.0),
        models::KPoint(-0.21, 0.34, 0.0)};
    constexpr double step = 1e-6;

    for (const auto& k : points) {
        const auto h = models::decorated_graphene_hamiltonian(k, params);
        Eigen::SelfAdjointEigenSolver<models::Matrix> solver(h);
        expect(solver.info() == Eigen::Success, "decorated-graphene diagonalization failed");

        const double energy = std::sqrt(
            params.decoration * params.decoration +
            std::norm(models::graphene_f(k, params.hopping)));
        Eigen::Vector3d expected_energies;
        expected_energies << -params.chemical_potential - energy,
            -params.chemical_potential, -params.chemical_potential + energy;
        expect_matrix_near(solver.eigenvalues(), expected_energies, 1e-12,
                           "decorated-graphene flat-band spectrum");

        for (int direction = 0; direction < 2; ++direction) {
            models::KPoint displacement = models::KPoint::Zero();
            displacement[direction] = step;
            const auto numerical_derivative =
                ((models::decorated_graphene_hamiltonian(k + displacement, params) -
                  models::decorated_graphene_hamiltonian(k - displacement, params)) /
                 (2.0 * step))
                    .eval();
            expect_matrix_near(
                numerical_derivative,
                models::decorated_graphene_derivative(k, direction, params.hopping), 1e-8,
                "decorated-graphene analytic derivative");
        }
    }
}

void flat_band_geometry_matches_analytic_eigenvector() {
    const models::DecoratedGrapheneParams params{1.2, 0.8, 0.3};
    const auto grid = monkhorst_pack_2d(4);
    const auto result = bdg::flat_band_geometry(
        hamiltonian_callback(params), derivative_callback(params), grid.points,
        grid.weights, 1e-10, 1e-10);

    expect(result.band_index == 1, "the middle band must be identified as flat");
    expect(result.flatness < 1e-10, "the middle band must be flat");
    expect_near(result.mean_energy, -params.chemical_potential, 1e-12,
                "flat-band mean energy");
    expect(result.energies.rows() == grid.points.rows() && result.energies.cols() == 3,
           "flat-band geometry must return all normal-state energies");

    Eigen::Matrix2cd weighted_qgt = Eigen::Matrix2cd::Zero();
    for (Eigen::Index i = 0; i < grid.points.rows(); ++i) {
        const auto k = grid.points.row(i).transpose();
        const auto expected_qgt = models::analytic_flat_band_qgt(k, params);
        expect_matrix_near(result.qgt_k[static_cast<std::size_t>(i)], expected_qgt, 1e-8,
                           "flat-band QGT at an individual k-point");
        weighted_qgt += grid.weights[i] * result.qgt_k[static_cast<std::size_t>(i)];
    }
    weighted_qgt /= grid.weights.sum();
    expect_matrix_near(result.qgt, weighted_qgt, 1e-12,
                       "weighted flat-band QGT");
    expect_matrix_near(result.metric, result.metric.transpose(), 1e-12,
                       "quantum metric symmetry");
    expect_matrix_near(result.berry_curvature,
                       -result.berry_curvature.transpose(), 1e-12,
                       "Berry-curvature antisymmetry");

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> metric_solver(result.metric);
    expect(metric_solver.info() == Eigen::Success &&
               metric_solver.eigenvalues().minCoeff() >= -1e-10,
           "the quantum metric must be positive semidefinite");
}

void degenerate_flat_band_is_rejected() {
    models::DecoratedGrapheneParams params;
    params.decoration = 0.0;
    Eigen::MatrixXd points(1, 3);
    points << 1.0 / 3.0, 2.0 / 3.0, 0.0;
    const Eigen::VectorXd weights = Eigen::VectorXd::Ones(1);

    expect_throw<std::invalid_argument>(
        [&] {
            bdg::quantum_geometry(hamiltonian_callback(params), derivative_callback(params),
                                  points, weights, 1, 1e-10);
        },
        "degenerate decorated-graphene bands");
}

void superfluid_response_is_consistent() {
    const models::DecoratedGrapheneParams params;
    const auto grid = monkhorst_pack_2d(3);
    const auto hamiltonian = hamiltonian_callback(params);
    Eigen::VectorXcd delta(3);
    delta << 0.1, 0.2, 0.3;

    const auto components = bdg::superfluid_weight_components(
        hamiltonian, grid.points, grid.weights, delta, 0.1, 2e-4, 1e-10);
    expect_matrix_near(components.conventional + components.geometric, components.total,
                       1e-10, "conventional plus geometric response");

    const auto total = bdg::superfluid_weight(
        hamiltonian, grid.points, grid.weights, delta, 0.1, 0.005, true);
    expect_matrix_near(components.total, total.tensor, 2e-4,
                       "perturbative and finite-q superfluid weights");

    delta.setZero();
    const auto zero_components = bdg::superfluid_weight_components(
        hamiltonian, grid.points, grid.weights, delta, 0.1, 2e-4, 1e-10);
    const Eigen::Matrix2d zero = Eigen::Matrix2d::Zero();
    expect_matrix_near(zero_components.total, zero, 1e-10,
                       "zero-pairing total response");
    expect_matrix_near(zero_components.conventional, zero, 1e-10,
                       "zero-pairing conventional response");
    expect_matrix_near(zero_components.geometric, zero, 1e-10,
                       "zero-pairing geometric response");
}

} // namespace

int main() {
    int failures = 0;
    failures += run_test("decorated-graphene spectrum and derivative", spectrum_and_derivative);
    failures += run_test("decorated-graphene analytic flat-band geometry",
                         flat_band_geometry_matches_analytic_eigenvector);
    failures += run_test("decorated-graphene degenerate-band handling",
                         degenerate_flat_band_is_rejected);
    failures += run_test("decorated-graphene superfluid response",
                         superfluid_response_is_consistent);
    return failures == 0 ? 0 : 1;
}
