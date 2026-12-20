#pragma once

#include <Eigen/Dense>

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace quant_met_test {

struct KGrid {
    Eigen::MatrixXd points;
    Eigen::VectorXd weights;
};

inline KGrid monkhorst_pack_2d(int n_k) {
    if (n_k < 1) {
        throw std::invalid_argument("n_k must be positive");
    }
    KGrid grid{Eigen::MatrixXd(n_k * n_k, 3),
               Eigen::VectorXd::Constant(n_k * n_k, 1.0 / (n_k * n_k))};
    for (int i = 0; i < n_k; ++i) {
        for (int j = 0; j < n_k; ++j) {
            const int row = i * n_k + j;
            grid.points(row, 0) = (static_cast<double>(i) + 0.5) / n_k - 0.5;
            grid.points(row, 1) = (static_cast<double>(j) + 0.5) / n_k - 0.5;
            grid.points(row, 2) = 0.0;
        }
    }
    return grid;
}

inline void expect(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

inline void expect_near(double actual, double expected, double tolerance,
                        const std::string& label) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance) {
        std::ostringstream message;
        message.precision(17);
        message << label << ": expected " << expected << ", got " << actual
                << " (tolerance " << tolerance << ")";
        throw std::runtime_error(message.str());
    }
}

template <typename DerivedA, typename DerivedB>
void expect_matrix_near(const Eigen::MatrixBase<DerivedA>& actual,
                        const Eigen::MatrixBase<DerivedB>& expected, double tolerance,
                        const std::string& label) {
    expect(actual.rows() == expected.rows() && actual.cols() == expected.cols(),
           label + ": matrix shapes differ");
    for (Eigen::Index row = 0; row < actual.rows(); ++row) {
        for (Eigen::Index col = 0; col < actual.cols(); ++col) {
            const double error = std::abs(actual.derived()(row, col) - expected.derived()(row, col));
            if (!std::isfinite(error) || error > tolerance) {
                std::ostringstream message;
                message.precision(17);
                message << label << ": mismatch at (" << row << ", " << col << ")"
                        << ", error " << error << " (tolerance " << tolerance << ")";
                throw std::runtime_error(message.str());
            }
        }
    }
}

template <typename Exception, typename Callable>
void expect_throw(Callable&& callable, const std::string& label) {
    try {
        std::forward<Callable>(callable)();
    } catch (const Exception&) {
        return;
    } catch (const std::exception& error) {
        throw std::runtime_error(label + ": expected a different exception: " + error.what());
    } catch (...) {
        throw std::runtime_error(label + ": expected a different exception");
    }
    throw std::runtime_error(label + ": expected an exception, but none was thrown");
}

inline int run_test(const std::string& name, const std::function<void()>& test) {
    try {
        test();
        std::cout << "[PASS] " << name << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << name << ": " << error.what() << '\n';
    } catch (...) {
        std::cerr << "[FAIL] " << name << ": unknown exception\n";
    }
    return 1;
}

} // namespace quant_met_test
