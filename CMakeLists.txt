cmake_minimum_required(VERSION 3.24)
project(ekf_vio VERSION 0.2.0 LANGUAGES CXX)

# Dependencies are provided by Conan (see conanfile.py):
#   conan install . -pr:a conan/profiles/macos --build=missing   # or conan/profiles/linux
#   cmake --preset conan-release && cmake --build --preset conan-release

# ──────────────────────────────────────────────────────────────────────────────
# Build type
# ──────────────────────────────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ──────────────────────────────────────────────────────────────────────────────
# Options
# ──────────────────────────────────────────────────────────────────────────────
option(WITH_RERUN "Build euroc_runner with Rerun visualization" ON)
option(WITH_PROFILER "Compile the easy_profiler blocks (euroc_runner --profile)" ON)
option(BUILD_TESTING "Build unit tests" ON)
option(USE_COVERAGE "Instrument for coverage (llvm-cov with Clang, gcov with GCC)" OFF)
option(EKF_VIO_CLANG_TIDY "Run clang-tidy on project targets while compiling" OFF)

# ──────────────────────────────────────────────────────────────────────────────
# Warning flags (applied per-target below to avoid leaking into dependencies)
# ──────────────────────────────────────────────────────────────────────────────
set(EKF_VIO_WARN_FLAGS
    -Wall -Wextra -Wpedantic -Werror
    -Wno-unknown-warning-option  # lets clang/clang-tidy ignore GCC-specific flags
)
# GCC 13+ false-positives in fmt/spdlog templates
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  list(APPEND EKF_VIO_WARN_FLAGS -Wno-error=stringop-overflow -Wno-error=array-bounds)
endif()

if(USE_COVERAGE)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Source-based coverage: stays line-accurate in optimised builds.
    set(EKF_VIO_COVERAGE_COMPILE -fprofile-instr-generate -fcoverage-mapping)
    set(EKF_VIO_COVERAGE_LINK -fprofile-instr-generate)
  else()
    set(EKF_VIO_COVERAGE_COMPILE --coverage)
    set(EKF_VIO_COVERAGE_LINK --coverage)
  endif()
endif()

if(EKF_VIO_CLANG_TIDY)
  find_program(CLANG_TIDY_EXE NAMES clang-tidy REQUIRED)
endif()

# Apply the project's warning flags (and coverage and clang-tidy, when enabled) to a target.
# Extra arguments are appended to the clang-tidy command line.
function(ekf_vio_target_defaults target)
  target_compile_options(${target} PRIVATE ${EKF_VIO_WARN_FLAGS} ${EKF_VIO_COVERAGE_COMPILE})
  target_link_options(${target} PRIVATE ${EKF_VIO_COVERAGE_LINK})
  if(EKF_VIO_CLANG_TIDY)
    # Build the command as a list: an empty ARGN must not leave a trailing ""
    # argument, which clang-tidy would treat as an input file.
    set(tidy_cmd "${CLANG_TIDY_EXE}" "--warnings-as-errors=*" ${ARGN})
    set_target_properties(${target} PROPERTIES CXX_CLANG_TIDY "${tidy_cmd}")
  endif()
endfunction()

# ──────────────────────────────────────────────────────────────────────────────
# Dependencies
# ──────────────────────────────────────────────────────────────────────────────
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenCV 4 REQUIRED)
find_package(Sophus REQUIRED)
find_package(spdlog REQUIRED)
find_package(yaml-cpp REQUIRED)

# ──────────────────────────────────────────────────────────────────────────────
# Library: ekf_vio_core  (Schmidt-MSCKF + StereoTracker)
# ──────────────────────────────────────────────────────────────────────────────
add_library(ekf_vio_core
    src/camera_model.cpp
    src/config.cpp
    src/feature_selector.cpp
    src/guided_matcher.cpp
    src/imu_propagator.cpp
    src/motion_prior.cpp
    src/patch_aligner.cpp
    src/static_initializer.cpp
    src/imu_preintegration.cpp
    src/dynamic_initializer.cpp
    src/stereo_window.cpp
    src/vi_window.cpp
    src/dynamic_start.cpp
    src/msckf_math.cpp
    src/schmidt_msckf.cpp
    src/stereo_tracker.cpp
    src/stereo_rectifier.cpp
    src/euroc_reader.cpp
)

target_include_directories(ekf_vio_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(ekf_vio_core PUBLIC
    Eigen3::Eigen
    opencv::opencv
    Sophus::Sophus
    spdlog::spdlog
    yaml-cpp::yaml-cpp
)
ekf_vio_target_defaults(ekf_vio_core)
# Vectorises the `omp simd` loops of the patch aligner; no OpenMP runtime
set_source_files_properties(src/patch_aligner.cpp PROPERTIES COMPILE_OPTIONS -fopenmp-simd)

# Profiling blocks (include/ekf_vio/profiler.hpp).  Compiled in, a block costs one flag test until
# a capture is started; OFF removes them and the dependency.
if(WITH_PROFILER)
  find_package(easy_profiler REQUIRED)
  target_link_libraries(ekf_vio_core PUBLIC easy_profiler)
  # easy_profiler's macros are empty without its own define, which the Conan package does not set
  target_compile_definitions(ekf_vio_core PUBLIC EKF_VIO_WITH_PROFILER BUILD_WITH_EASY_PROFILER=1)
endif()

# ──────────────────────────────────────────────────────────────────────────────
# Executable: euroc_runner (Schmidt-MSCKF VIO)
# ──────────────────────────────────────────────────────────────────────────────
add_executable(euroc_runner
    app/euroc_main.cpp
    app/euroc_runner.cpp
    app/run_options.cpp
    app/analysis_log.cpp
)
target_link_libraries(euroc_runner PRIVATE ekf_vio_core)
if(WITH_RERUN)
  ekf_vio_target_defaults(euroc_runner -checks=-performance-move-const-arg)
else()
  ekf_vio_target_defaults(euroc_runner)
endif()


# ──────────────────────────────────────────────────────────────────────────────
# Rerun visualization (default ON)
#
# The Rerun C++ SDK is not packaged on ConanCenter: fetch the release archive and
# build it against the Arrow C++ library that Conan provides.
# Configure with -DWITH_RERUN=OFF (conan: -o with_rerun=False) for a headless build.
# ──────────────────────────────────────────────────────────────────────────────
if(WITH_RERUN)
  set(EKF_VIO_RERUN_VERSION 0.47.0)
  set(RERUN_DOWNLOAD_AND_BUILD_ARROW OFF CACHE BOOL "" FORCE)

  include(FetchContent)
  FetchContent_Declare(rerun_sdk
    URL https://github.com/rerun-io/rerun/releases/download/${EKF_VIO_RERUN_VERSION}/rerun_cpp_sdk.zip
    URL_HASH SHA256=4a85141465008e875c8d845104e996f1b1d506f866bea3e70973eede55de1bce
    DOWNLOAD_EXTRACT_TIMESTAMP ON
  )
  FetchContent_MakeAvailable(rerun_sdk)
  # Treat Rerun headers as system headers so -Werror/clang-tidy ignore them.
  # Its ~200 small sources are merged into a few, which compiles much faster.
  set_target_properties(rerun_sdk PROPERTIES
      UNITY_BUILD ON
      UNITY_BUILD_BATCH_SIZE 16
      INTERFACE_SYSTEM_INCLUDE_DIRECTORIES $<TARGET_PROPERTY:rerun_sdk,INTERFACE_INCLUDE_DIRECTORIES>)

  target_sources(euroc_runner PRIVATE app/rerun_logger.cpp)
  target_link_libraries(euroc_runner PRIVATE rerun_sdk)
  target_compile_definitions(euroc_runner PRIVATE EKF_VIO_WITH_RERUN)
endif()

# ──────────────────────────────────────────────────────────────────────────────
# Install
# ──────────────────────────────────────────────────────────────────────────────
include(GNUInstallDirs)
install(TARGETS ekf_vio_core euroc_runner
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY config DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME})

# ──────────────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────────────
if(BUILD_TESTING)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)

  function(ekf_vio_add_gtest name)
    add_executable(${name} test/${name}.cpp)
    target_link_libraries(${name} PRIVATE ekf_vio_core GTest::gtest_main)
    ekf_vio_target_defaults(${name})
    # One ctest entry per binary, so a per-test TIMEOUT applies to the whole suite.
    add_test(NAME ${name} COMMAND ${name})
  endfunction()

  ekf_vio_add_gtest(stereo_tracker_test)
  ekf_vio_add_gtest(camera_model_test)
  ekf_vio_add_gtest(guided_matcher_test)
  ekf_vio_add_gtest(motion_prior_test)
  ekf_vio_add_gtest(patch_aligner_test)
  ekf_vio_add_gtest(feature_selector_test)
  ekf_vio_add_gtest(euroc_reader_test)
  ekf_vio_add_gtest(config_test)
  target_compile_definitions(config_test PRIVATE
    EKF_VIO_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/config")

  # Includes a Monte Carlo simulator run: allow for Debug + coverage builds
  ekf_vio_add_gtest(schmidt_msckf_test)
  target_include_directories(schmidt_msckf_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test)
  set_tests_properties(schmidt_msckf_test PROPERTIES TIMEOUT 600)

  # Ordering of IMU samples and frames at the exposure time
  ekf_vio_add_gtest(sequencer_test)

  # Online calibration on the simulator (tens of seconds of simulated motion)
  ekf_vio_add_gtest(calibration_test)
  target_include_directories(calibration_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test)
  set_tests_properties(calibration_test PROPERTIES TIMEOUT 600)

  # Monte Carlo consistency test: allow for Debug builds (unoptimised Eigen)
  ekf_vio_add_gtest(imu_propagator_test)
  target_include_directories(imu_propagator_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test)
  set_tests_properties(imu_propagator_test PROPERTIES TIMEOUT 300)

  # Start from rest: estimate, covariance and detection (1000-start Monte Carlo)
  ekf_vio_add_gtest(static_initializer_test)

  # Preintegrated IMU readings: bias Jacobians and covariance (Monte Carlo)
  ekf_vio_add_gtest(imu_preintegration_test)
  target_include_directories(imu_preintegration_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test)

  # Start in motion: solver accuracy and covariance on simulated handheld motion
  ekf_vio_add_gtest(dynamic_initializer_test)
  target_include_directories(dynamic_initializer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test)

  # Window bundle adjustment: poses and their covariance, and the chain into the solver
  ekf_vio_add_gtest(stereo_window_test)
  target_include_directories(stereo_window_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test)

  # Monte Carlo NEES tool on the synthetic simulator (not a test; run by hand)
  add_executable(sim_nees test/sim/sim_nees_main.cpp)
  target_include_directories(sim_nees PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test/sim)
  target_link_libraries(sim_nees PRIVATE ekf_vio_core)
  ekf_vio_target_defaults(sim_nees)
endif()
