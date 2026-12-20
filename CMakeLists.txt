cmake_minimum_required(VERSION 3.27)
project(quant_met_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
if(APPLE)
    # Point CMake explicitly to Homebrew's OpenMP directory location
    # so find_package handles architecture probing safely under the hood.
    if(EXISTS "/opt/homebrew/opt/libomp")
        set(OpenMP_ROOT "/opt/homebrew/opt/libomp")
    else()
        set(OpenMP_ROOT "/usr/local/opt/libomp")
    endif()
endif()
find_package(OpenMP REQUIRED)

pybind11_add_module(quant_met_core src/bindings.cpp src/bdg_solver.cpp src/bdg_response.cpp)

target_include_directories(quant_met_core PRIVATE include)

target_link_libraries(quant_met_core PRIVATE
        OpenMP::OpenMP_CXX
        Eigen3::Eigen
        pybind11::module
)

# Disable Eigen vectorization to work around ARM64 NEON bug in SelfAdjointEigenSolver
# with complex matrices (Eigen 5.0.1 conj_helper<Packet1cd> missing pmul)
target_compile_definitions(quant_met_core PRIVATE EIGEN_DONT_VECTORIZE)

set_target_properties(quant_met_core PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/quant_met"
)

option(QUANT_MET_BUILD_TESTS "Build native C++ tests" OFF)
if(QUANT_MET_BUILD_TESTS)
    enable_testing()

    add_library(quant_met_test_core STATIC
            src/bdg_solver.cpp
            src/bdg_response.cpp
    )
    target_include_directories(quant_met_test_core PUBLIC include)
    target_link_libraries(quant_met_test_core PUBLIC
            OpenMP::OpenMP_CXX
            Eigen3::Eigen
    )
    target_compile_definitions(quant_met_test_core PRIVATE EIGEN_DONT_VECTORIZE)

    function(add_quant_met_test target source)
        add_executable(${target} ${source})
        target_include_directories(${target} PRIVATE tests/cpp)
        target_link_libraries(${target} PRIVATE quant_met_test_core)
        add_test(NAME ${target} COMMAND ${target})
    endfunction()

    add_quant_met_test(square_lattice_test tests/cpp/square_lattice_test.cpp)
    add_quant_met_test(decorated_graphene_test tests/cpp/decorated_graphene_test.cpp)
endif()
