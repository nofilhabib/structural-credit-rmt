cmake_minimum_required(VERSION 3.20)

project(structural_credit_rmt VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CREDIT_ENABLE_OPENMP "Enable OpenMP multithreading" ON)
option(CREDIT_ENABLE_SANITIZERS "Enable ASan + UBSan on C++ core and tests" OFF)
option(CREDIT_BUILD_PYTHON "Build nanobind Python extension _credit_core" ON)
option(CREDIT_BUILD_TESTS "Build Catch2 C++ numerical stability tests" ON)
option(CREDIT_BUILD_BENCHMARKS "Build Google Benchmark suite" ON)
option(CREDIT_NATIVE_ARCH "Enable host-native SIMD architecture tuning in Release builds" ON)

set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

include(CheckCXXCompilerFlag)
include(FetchContent)

# ---------------------------------------------------------------------------
# Architecture Tuning (Apple Silicon -mcpu=native vs x86 -march=native)
# ---------------------------------------------------------------------------
set(CREDIT_ARCH_FLAGS "")
if(CREDIT_NATIVE_ARCH AND NOT CREDIT_ENABLE_SANITIZERS)
  check_cxx_compiler_flag("-mcpu=native" HAS_MCPU_NATIVE)
  if(HAS_MCPU_NATIVE)
    list(APPEND CREDIT_ARCH_FLAGS "-mcpu=native")
  else()
    check_cxx_compiler_flag("-march=native" HAS_MARCH_NATIVE)
    if(HAS_MARCH_NATIVE)
      list(APPEND CREDIT_ARCH_FLAGS "-march=native")
    endif()
  endif()
endif()

# ---------------------------------------------------------------------------
# OpenMP Detection (Apple Clang + Homebrew libomp vs standard find_package)
# ---------------------------------------------------------------------------
set(CREDIT_OPENMP_TARGET "")
if(CREDIT_ENABLE_OPENMP)
  if(APPLE)
    set(_libomp_candidates "/opt/homebrew/opt/libomp" "/usr/local/opt/libomp")
    set(_libomp_prefix "")
    foreach(_cand IN LISTS _libomp_candidates)
      if(EXISTS "${_cand}/include/omp.h" AND EXISTS "${_cand}/lib/libomp.dylib")
        set(_libomp_prefix "${_cand}")
        break()
      endif()
    endforeach()

    if(_libomp_prefix)
      message(STATUS "Found Homebrew libomp at ${_libomp_prefix}")
      add_library(credit_openmp INTERFACE)
      target_compile_options(credit_openmp INTERFACE -Xpreprocessor -fopenmp)
      target_include_directories(credit_openmp SYSTEM INTERFACE "${_libomp_prefix}/include")
      target_link_libraries(credit_openmp INTERFACE "${_libomp_prefix}/lib/libomp.dylib")
      list(APPEND CMAKE_BUILD_RPATH "${_libomp_prefix}/lib")
      list(APPEND CMAKE_INSTALL_RPATH "${_libomp_prefix}/lib")
      set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
      set(CREDIT_OPENMP_TARGET credit_openmp)
    else()
      find_package(OpenMP QUIET)
      if(OpenMP_CXX_FOUND)
        set(CREDIT_OPENMP_TARGET OpenMP::OpenMP_CXX)
      else()
        message(WARNING "OpenMP requested on macOS but libomp not found; building single-threaded.")
      endif()
    endif()
  else()
    find_package(OpenMP REQUIRED)
    set(CREDIT_OPENMP_TARGET OpenMP::OpenMP_CXX)
  endif()
endif()

# ---------------------------------------------------------------------------
# Dependencies: Eigen3 (System CONFIG first, FetchContent fallback)
# ---------------------------------------------------------------------------
find_package(Eigen3 CONFIG QUIET)
if(NOT Eigen3_FOUND)
  message(STATUS "System Eigen3 not found; fetching Eigen 3.4.0 via FetchContent")
  FetchContent_Declare(
    eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  )
  FetchContent_MakeAvailable(eigen)
  if(NOT TARGET Eigen3::Eigen)
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${eigen_SOURCE_DIR}"
    )
  endif()
endif()

# ---------------------------------------------------------------------------
# Core C++20 Library Target: credit_core
# ---------------------------------------------------------------------------
add_library(credit_core STATIC
  src/math_utils.cpp
  src/merton_solver.cpp
  src/black_cox.cpp
  src/rmt_denoiser.cpp
  src/copula_mc.cpp
)

target_include_directories(credit_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(credit_core PUBLIC Eigen3::Eigen)

if(CREDIT_OPENMP_TARGET)
  target_link_libraries(credit_core PUBLIC ${CREDIT_OPENMP_TARGET})
  target_compile_definitions(credit_core PUBLIC CREDIT_HAS_OPENMP=1)
else()
  target_compile_definitions(credit_core PUBLIC CREDIT_HAS_OPENMP=0)
endif()

target_compile_options(credit_core PRIVATE
  -Wall -Wextra -Wpedantic -Werror=return-type
  $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:${CREDIT_ARCH_FLAGS}>
)

if(CREDIT_ENABLE_SANITIZERS)
  set(_san_flags -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
  target_compile_options(credit_core PUBLIC ${_san_flags})
  target_link_options(credit_core PUBLIC -fsanitize=address,undefined)
endif()

# ---------------------------------------------------------------------------
# Python Zero-Copy Bindings via nanobind
# ---------------------------------------------------------------------------
if(CREDIT_BUILD_PYTHON)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE _nanobind_cmake_dir
    RESULT_VARIABLE _nanobind_rc
  )
  if(NOT _nanobind_rc EQUAL 0 OR NOT _nanobind_cmake_dir)
    message(FATAL_ERROR "Failed to locate nanobind CMake dir via ${Python_EXECUTABLE} -m nanobind --cmake_dir")
  endif()
  list(APPEND CMAKE_PREFIX_PATH "${_nanobind_cmake_dir}")
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(_credit_core NB_STATIC bindings/py_module.cpp)
  target_link_libraries(_credit_core PRIVATE credit_core)
  target_compile_options(_credit_core PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:${CREDIT_ARCH_FLAGS}>
  )
  if(APPLE AND CREDIT_OPENMP_TARGET AND DEFINED _libomp_prefix AND _libomp_prefix)
    set_target_properties(_credit_core PROPERTIES
      BUILD_RPATH "${_libomp_prefix}/lib"
      INSTALL_RPATH "${_libomp_prefix}/lib"
    )
  endif()
  install(TARGETS _credit_core LIBRARY DESTINATION structural_credit)
endif()

# ---------------------------------------------------------------------------
# Unit Tests (Catch2 v3)
# ---------------------------------------------------------------------------
if(CREDIT_BUILD_TESTS)
  enable_testing()
  find_package(Catch2 3 CONFIG QUIET)
  if(NOT Catch2_FOUND)
    message(STATUS "System Catch2 v3 not found; fetching Catch2 v3.7.1 via FetchContent")
    FetchContent_Declare(
      Catch2
      URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.7.1.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(Catch2)
  endif()

  add_executable(test_numerical_stability tests/test_numerical_stability.cpp)
  target_link_libraries(test_numerical_stability PRIVATE credit_core Catch2::Catch2WithMain)
  target_compile_options(test_numerical_stability PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:${CREDIT_ARCH_FLAGS}>
  )
  if(CREDIT_ENABLE_SANITIZERS)
    target_compile_options(test_numerical_stability PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g)
    target_link_options(test_numerical_stability PRIVATE -fsanitize=address,undefined)
  endif()

  include(CTest)
  add_test(NAME numerical_stability COMMAND test_numerical_stability)
endif()

# ---------------------------------------------------------------------------
# Microbenchmarks (Google Benchmark)
# ---------------------------------------------------------------------------
if(CREDIT_BUILD_BENCHMARKS)
  find_package(benchmark CONFIG QUIET)
  if(NOT benchmark_FOUND)
    message(STATUS "System Google Benchmark not found; fetching v1.9.1 via FetchContent")
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
      benchmark
      URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(benchmark)
  endif()

  add_executable(bench_solver_copula benchmarks/bench_solver_copula.cpp)
  target_link_libraries(bench_solver_copula PRIVATE credit_core benchmark::benchmark)
  target_compile_options(bench_solver_copula PRIVATE
    -Wall -Wextra -Wpedantic
    $<$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>>:${CREDIT_ARCH_FLAGS}>
  )
endif()
