#include <pybind11/eigen.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bdg_response.h"
#include "bdg_solver.h"
#include "quant_met.h"

namespace py = pybind11;

PYBIND11_MODULE(quant_met_core, m) {
    m.doc() = "quant_met C++ computation engine";

    py::class_<bdg::SuperfluidWeightResult>(m, "SuperfluidWeightResult")
        .def_readonly("tensor", &bdg::SuperfluidWeightResult::tensor)
        .def_readonly("grand_potential", &bdg::SuperfluidWeightResult::grand_potential)
        .def_readonly("q_step", &bdg::SuperfluidWeightResult::q_step)
        .def_readonly("richardson", &bdg::SuperfluidWeightResult::richardson);
    py::class_<bdg::SuperfluidWeightComponentsResult>(m, "SuperfluidWeightComponentsResult")
        .def_readonly("total", &bdg::SuperfluidWeightComponentsResult::total)
        .def_readonly("conventional", &bdg::SuperfluidWeightComponentsResult::conventional)
        .def_readonly("geometric", &bdg::SuperfluidWeightComponentsResult::geometric)
        .def_readonly("response_step", &bdg::SuperfluidWeightComponentsResult::response_step);
    py::class_<bdg::QuantumGeometryResult>(m, "QuantumGeometryResult")
        .def_readonly("band_index", &bdg::QuantumGeometryResult::band_index)
        .def_readonly("qgt", &bdg::QuantumGeometryResult::qgt)
        .def_readonly("metric", &bdg::QuantumGeometryResult::metric)
        .def_readonly("berry_curvature", &bdg::QuantumGeometryResult::berry_curvature)
        .def_readonly("qgt_k", &bdg::QuantumGeometryResult::qgt_k)
        .def_readonly("energies", &bdg::QuantumGeometryResult::energies);
    py::class_<bdg::FlatBandGeometryResult>(m, "FlatBandGeometryResult")
        .def_readonly("band_index", &bdg::FlatBandGeometryResult::band_index)
        .def_readonly("flatness", &bdg::FlatBandGeometryResult::flatness)
        .def_readonly("mean_energy", &bdg::FlatBandGeometryResult::mean_energy)
        .def_readonly("qgt", &bdg::FlatBandGeometryResult::qgt)
        .def_readonly("metric", &bdg::FlatBandGeometryResult::metric)
        .def_readonly("berry_curvature", &bdg::FlatBandGeometryResult::berry_curvature)
        .def_readonly("qgt_k", &bdg::FlatBandGeometryResult::qgt_k)
        .def_readonly("energies", &bdg::FlatBandGeometryResult::energies);

    m.def("scale_matrix_parallel", &scale_matrix_parallel,
          "Scales a complex matrix concurrently using OpenMP",
          py::arg("input"), py::arg("factor"));

    m.def("gap_equation", py::overload_cast<>(&gap_equation),
          "Solve the three-orbital example self-consistently");

    m.def("gap_equation",
          py::overload_cast<const std::vector<BdgMatrix>&, const std::vector<BdgMatrix>&,
                            const Eigen::VectorXd&, const Eigen::VectorXd&, const BdgVector&, double,
                            const std::vector<KPoint>&, const FormFactor&>(&gap_equation),
          "Calculate one BdG gap-equation iteration",
          py::arg("h_k"), py::arg("h_q_minus_k"), py::arg("weights"),
          py::arg("hubbard_int_orbital_basis"), py::arg("delta_orbital_basis"), py::arg("beta"),
          py::arg("k_points") = std::vector<KPoint>{}, py::arg("form_factor") = nullptr);

    m.def("self_consistency_loop", &self_consistency_loop,
          "Solve the BdG gap equation self-consistently",
          py::arg("h_k"), py::arg("h_q_minus_k"), py::arg("weights"),
          py::arg("hubbard_int_orbital_basis"), py::arg("beta"), py::arg("epsilon"),
          py::arg("max_iter"), py::arg("delta_init"), py::arg("mixing") = 0.2,
          py::arg("k_points") = std::vector<KPoint>{}, py::arg("form_factor") = nullptr);

    // Hamiltonian-agnostic response and geometry kernels. The caller supplies
    // H(k) and dH/dk_direction as Python callables; no lattice model is built in.
    m.def("superfluid_weight", &bdg::superfluid_weight,
          "Total fixed-gap superfluid weight for a supplied Hamiltonian",
          py::arg("hamiltonian"), py::arg("k_points"), py::arg("weights"),
          py::arg("delta_orbital_basis"), py::arg("temperature") = 0.0,
          py::arg("q_step") = 0.005, py::arg("richardson") = true);
    m.def("superfluid_weight_self_consistent", &bdg::superfluid_weight_self_consistent,
          "Self-consistent superfluid weight: solves gap equation at each q",
          py::arg("hamiltonian"), py::arg("k_points"), py::arg("weights"),
          py::arg("hubbard_int_orbital_basis"), py::arg("temperature") = 0.0,
          py::arg("q_step") = 0.005, py::arg("richardson") = true,
          py::arg("epsilon") = 1e-4, py::arg("max_iter") = 2000,
          py::arg("mixing") = 0.2);
    m.def("superfluid_weight_components", &bdg::superfluid_weight_components,
          "Band-resolved conventional and geometric superfluid-weight response",
          py::arg("hamiltonian"), py::arg("k_points"), py::arg("weights"),
          py::arg("delta_orbital_basis"), py::arg("temperature") = 0.0,
          py::arg("response_step") = 2e-4, py::arg("degeneracy_tol") = 1e-10);
    m.def("quantum_geometry", &bdg::quantum_geometry,
          "Normal-state quantum geometry for a supplied Hamiltonian and derivative",
          py::arg("hamiltonian"), py::arg("derivative"), py::arg("k_points"),
          py::arg("weights"), py::arg("band_index") = 1,
          py::arg("degeneracy_tol") = 1e-8);
    m.def("flat_band_geometry", &bdg::flat_band_geometry,
          "Flat-band quantum geometry for a supplied Hamiltonian and derivative",
          py::arg("hamiltonian"), py::arg("derivative"), py::arg("k_points"),
          py::arg("weights"), py::arg("flatness_tol") = 1e-8,
          py::arg("degeneracy_tol") = 1e-8);
}
