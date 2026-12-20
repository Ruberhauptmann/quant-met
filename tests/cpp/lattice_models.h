#pragma once

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace quant_met_test::models {

using Matrix = Eigen::MatrixXcd;
using KPoint = Eigen::Vector3d;

constexpr double pi = 3.141592653589793238462643383279502884;

inline Matrix square_lattice_hamiltonian(const KPoint& k, double hopping = -1.0,
                                         double chemical_potential = 0.0) {
    Matrix h = Matrix::Zero(1, 1);
    h(0, 0) = 2.0 * hopping *
                  (std::cos(2.0 * pi * k[0]) + std::cos(2.0 * pi * k[1])) -
              chemical_potential;
    return h;
}

struct DecoratedGrapheneParams {
    double hopping = 1.0;
    double decoration = 1.0;
    double chemical_potential = 0.0;
};

inline std::complex<double> graphene_f(const KPoint& k, double hopping) {
    const std::complex<double> phase_x = std::exp(std::complex<double>(0.0, -2.0 * pi * k[0]));
    const std::complex<double> phase_y = std::exp(std::complex<double>(0.0, -2.0 * pi * k[1]));
    return hopping * (1.0 + phase_x + phase_y);
}

inline std::array<std::complex<double>, 2> graphene_f_derivative(const KPoint& k,
                                                                  double hopping) {
    return {
        -2.0 * pi * std::complex<double>(0.0, 1.0) * hopping *
            std::exp(std::complex<double>(0.0, -2.0 * pi * k[0])),
        -2.0 * pi * std::complex<double>(0.0, 1.0) * hopping *
            std::exp(std::complex<double>(0.0, -2.0 * pi * k[1]))};
}

inline Matrix decorated_graphene_hamiltonian(const KPoint& k,
                                             const DecoratedGrapheneParams& params) {
    const auto f = graphene_f(k, params.hopping);
    Matrix h = Matrix::Zero(3, 3);
    h(0, 1) = f;
    h(1, 0) = std::conj(f);
    h(0, 2) = params.decoration;
    h(2, 0) = params.decoration;
    h.diagonal().setConstant(-params.chemical_potential);
    return h;
}

inline Matrix decorated_graphene_derivative(const KPoint& k, int direction,
                                            double hopping) {
    if (direction != 0 && direction != 1) {
        throw std::invalid_argument("direction must be 0 or 1");
    }
    const auto derivative_f = graphene_f_derivative(k, hopping)[direction];
    Matrix derivative = Matrix::Zero(3, 3);
    derivative(0, 1) = derivative_f;
    derivative(1, 0) = std::conj(derivative_f);
    return derivative;
}

inline std::complex<double> inner_product(const Eigen::Vector3cd& left,
                                          const Eigen::Vector3cd& right) {
    std::complex<double> result{0.0, 0.0};
    for (Eigen::Index i = 0; i < left.size(); ++i) {
        result += std::conj(left[i]) * right[i];
    }
    return result;
}

// Independent QGT reference from u = (0, V/E, -f/E), E = sqrt(V^2 + |f|^2).
inline Eigen::Matrix2cd analytic_flat_band_qgt(const KPoint& k,
                                               const DecoratedGrapheneParams& params) {
    const auto f = graphene_f(k, params.hopping);
    const auto df = graphene_f_derivative(k, params.hopping);
    const double energy =
        std::sqrt(params.decoration * params.decoration + std::norm(f));
    if (energy <= 1e-14) {
        throw std::runtime_error("flat-band eigenvector is degenerate");
    }

    Eigen::Vector3cd eigenvector;
    eigenvector << 0.0, params.decoration / energy, -f / energy;
    std::array<Eigen::Vector3cd, 2> eigenvector_derivative;
    std::array<double, 2> energy_derivative;
    for (int direction = 0; direction < 2; ++direction) {
        energy_derivative[direction] =
            std::real(std::conj(f) * df[direction]) / energy;
        eigenvector_derivative[direction] <<
            0.0,
            -params.decoration * energy_derivative[direction] / (energy * energy),
            -df[direction] / energy +
                f * energy_derivative[direction] / (energy * energy);
    }

    Eigen::Matrix2cd qgt;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            qgt(i, j) =
                inner_product(eigenvector_derivative[i], eigenvector_derivative[j]) -
                inner_product(eigenvector_derivative[i], eigenvector) *
                    inner_product(eigenvector, eigenvector_derivative[j]);
        }
    }
    return qgt;
}

} // namespace quant_met_test::models
