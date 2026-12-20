#include <Eigen/Dense>

#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#include "bdg_response.h"
#include "bdg_solver.h"
#include "lattice_models.h"
#include "test_utils.h"

namespace {

using quant_met_test::expect;
using quant_met_test::expect_matrix_near;
using quant_met_test::expect_near;
using quant_met_test::monkhorst_pack_2d;
using quant_met_test::run_test;
namespace models = quant_met_test::models;

void dispersion_and_k_grid() {
    const auto grid = monkhorst_pack_2d(4);
    expect(grid.points.rows() == 16 && grid.points.cols() == 3,
           "the 4x4 grid must contain 16 three-dimensional points");
    expect_near(grid.weights.sum(), 1.0, 1e-14, "k-point weights");

    expect_near(models::square_lattice_hamiltonian(models::KPoint::Zero())(0, 0).real(),
                -4.0, 1e-14, "dispersion at Gamma");
    expect_near(models::square_lattice_hamiltonian(models::KPoint(0.25, 0.0, 0.0))(0, 0).real(),
                -2.0, 1e-14, "dispersion at X");
    expect_near(models::square_lattice_hamiltonian(models::KPoint(0.5, 0.0, 0.0))(0, 0).real(),
                0.0, 1e-14, "dispersion at M");

    for (Eigen::Index i = 0; i < grid.points.rows(); ++i) {
        const auto k = grid.points.row(i).transpose();
        const auto h_k = models::square_lattice_hamiltonian(k);
        const auto h_minus_k = models::square_lattice_hamiltonian(-k);
        expect_matrix_near(h_k, h_minus_k, 1e-14, "square-lattice inversion symmetry");
    }
}

void gap_equation_matches_single_site_analytic_result() {
    const auto h = models::square_lattice_hamiltonian(models::KPoint::Zero());
    const std::vector<BdgMatrix> h_k = {h};
    const std::vector<BdgMatrix> h_q_minus_k = {h};
    const Eigen::VectorXd weights = Eigen::VectorXd::Ones(1);
    const Eigen::VectorXd interaction = Eigen::VectorXd::Constant(1, 2.0);
    const BdgVector initial_gap = BdgVector::Constant(1, 0.2);
    constexpr double beta = 10.0;

    const auto actual = gap_equation(h_k, h_q_minus_k, weights, interaction, initial_gap, beta);
    const double xi = h(0, 0).real();
    const double delta = initial_gap[0].real();
    const double energy = std::hypot(xi, delta);
    const double expected =
        interaction[0] * delta / (2.0 * energy) * std::tanh(beta * energy / 2.0);
    expect_near(actual[0].real(), expected, 1e-12, "analytic gap-equation iteration");
    expect_near(actual[0].imag(), 0.0, 1e-12, "gap-equation phase");

    const Eigen::VectorXd zero_interaction = Eigen::VectorXd::Zero(1);
    const auto zero = gap_equation(h_k, h_q_minus_k, weights, zero_interaction,
                                   initial_gap, beta);
    expect_near(std::abs(zero[0]), 0.0, 1e-14, "zero interaction");
}

void self_consistency_matches_zero_temperature_solution() {
    const auto h = models::square_lattice_hamiltonian(models::KPoint::Zero());
    const std::vector<BdgMatrix> h_k = {h};
    const std::vector<BdgMatrix> h_q_minus_k = {h};
    const Eigen::VectorXd weights = Eigen::VectorXd::Ones(1);
    const Eigen::VectorXd interaction = Eigen::VectorXd::Constant(1, 20.0);
    const BdgVector initial_gap = BdgVector::Constant(1, 0.1);

    const auto gap = self_consistency_loop(
        h_k, h_q_minus_k, weights, interaction, std::numeric_limits<double>::infinity(),
        1e-10, 10000, initial_gap, 0.5);
    const double xi = h(0, 0).real();
    const double expected = std::sqrt(std::pow(interaction[0] / 2.0, 2) - xi * xi);
    expect_near(gap[0].real(), expected, 1e-7, "zero-temperature self-consistent gap");
    expect_near(gap[0].imag(), 0.0, 1e-10, "self-consistent gap phase");
}

void single_band_response_has_no_geometric_part() {
    const auto grid = monkhorst_pack_2d(4);
    const bdg::Hamiltonian hamiltonian = [](const models::KPoint& k) {
        return models::square_lattice_hamiltonian(k);
    };
    BdgVector delta(1);
    delta << 0.2;

    const auto result = bdg::superfluid_weight_components(
        hamiltonian, grid.points, grid.weights, delta, 0.1, 2e-4, 1e-10);
    const Eigen::Matrix2d zero = Eigen::Matrix2d::Zero();
    expect_matrix_near(result.geometric, zero, 1e-10,
                       "single-band geometric response");
    expect_matrix_near(result.conventional, result.total, 1e-10,
                       "single-band conventional response");
    expect_near(result.total(0, 0), result.total(1, 1), 1e-8,
                "fourfold rotational symmetry");
    expect_near(result.total(0, 1), 0.0, 1e-8, "vanishing mixed response");

    delta.setZero();
    const auto normal = bdg::superfluid_weight_components(
        hamiltonian, grid.points, grid.weights, delta, 0.1, 2e-4, 1e-10);
    expect_matrix_near(normal.total, zero, 1e-10, "zero-pairing total response");
    expect_matrix_near(normal.conventional, zero, 1e-10,
                       "zero-pairing conventional response");
    expect_matrix_near(normal.geometric, zero, 1e-10,
                       "zero-pairing geometric response");
}

} // namespace

int main() {
    int failures = 0;
    failures += run_test("square-lattice dispersion and k-grid", dispersion_and_k_grid);
    failures += run_test("square-lattice analytic gap equation",
                         gap_equation_matches_single_site_analytic_result);
    failures += run_test("square-lattice self-consistency",
                         self_consistency_matches_zero_temperature_solution);
    failures += run_test("square-lattice single-band response",
                         single_band_response_has_no_geometric_part);
    return failures == 0 ? 0 : 1;
}
