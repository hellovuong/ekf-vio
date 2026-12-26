# Copyright (c) 2026, Long Vuong
# SPDX-License-Identifier: BSD-3-Clause
"""Conan 2 recipe: dependencies and development environment for ekf_vio.

Quick start (macOS; use conan/profiles/linux on Linux):

    conan install . -pr:a conan/profiles/macos --build=missing
    cmake --preset conan-release
    cmake --build --preset conan-release
    ctest --preset conan-release

The Rerun C++ SDK is not on ConanCenter. CMake fetches it with FetchContent and
links it against the Arrow C++ library provided here (see CMakeLists.txt).
"""

from conan import ConanFile
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout


class EkfVioConan(ConanFile):
    name = "ekf_vio"
    version = "0.1.0"
    license = "BSD-3-Clause"
    description = "EKF-based Visual-Inertial Odometry (stereo + 6-DOF IMU)"
    settings = "os", "arch", "compiler", "build_type"
    options = {
        "with_rerun": [True, False],
        "with_profiler": [True, False],
        "with_tests": [True, False],
        "coverage": [True, False],
    }
    default_options = {
        "with_rerun": True,
        "with_profiler": True,
        "with_tests": True,
        "coverage": False,
        # ── Sophus: use its basic logger, so it does not pin an fmt that clashes with spdlog's.
        "sophus/*:with_fmt": False,
        # ── OpenCV: build only the modules ekf_vio uses
        #    (core, imgproc, imgcodecs[PNG], features2d, video, calib3d + flann).
        "opencv/*:dnn": False,
        "opencv/*:gapi": False,
        "opencv/*:highgui": False,
        "opencv/*:ml": False,
        "opencv/*:objdetect": False,
        "opencv/*:photo": False,
        "opencv/*:stitching": False,
        "opencv/*:videoio": False,
        "opencv/*:with_ffmpeg": False,
        "opencv/*:with_jpeg": False,
        "opencv/*:with_jpeg2000": False,
        "opencv/*:with_tiff": False,
        "opencv/*:with_webp": False,
        "opencv/*:with_openexr": False,
        "opencv/*:with_wayland": False,
        "opencv/*:with_protobuf": False,
        "opencv/*:with_flatbuffers": False,
        "opencv/*:with_quirc": False,
        "opencv/*:with_tesseract": False,
        # ── Arrow (Rerun SDK only): the minimal core library; IPC is on by default.
        "arrow/*:parquet": False,
        "arrow/*:with_boost": False,
        "arrow/*:with_thrift": False,
        "arrow/*:with_zlib": False,
    }

    def requirements(self):
        self.requires("eigen/3.4.0")
        self.requires("opencv/4.14.0")
        self.requires("sophus/1.22.10")
        self.requires("spdlog/1.17.0")
        self.requires("yaml-cpp/0.9.0")
        if self.options.with_profiler:
            self.requires("easy_profiler/2.1.0")
        if self.options.with_rerun:
            # Rerun 0.47 is validated against Arrow 26 from ConanCenter.
            self.requires("arrow/26.0.1")

    def build_requirements(self):
        if self.options.with_tests:
            self.test_requires("gtest/1.18.0")

    def layout(self):
        cmake_layout(self)

    def generate(self):
        CMakeDeps(self).generate()
        tc = CMakeToolchain(self)
        tc.cache_variables["WITH_RERUN"] = bool(self.options.with_rerun)
        tc.cache_variables["WITH_PROFILER"] = bool(self.options.with_profiler)
        tc.cache_variables["BUILD_TESTING"] = bool(self.options.with_tests)
        tc.cache_variables["USE_COVERAGE"] = bool(self.options.coverage)
        tc.cache_variables["CMAKE_EXPORT_COMPILE_COMMANDS"] = True
        tc.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()
        if self.options.with_tests:
            cmake.test()
