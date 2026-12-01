# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 José Ignacio Aragón

cmake_minimum_required(VERSION 3.16)
project(axz VERSION 1.0.0 LANGUAGES C)

include(GNUInstallDirs)
include(CTest)

option(AXZ_BUILD_SHARED   "Build libaxz as a shared library (DLL/.so/.dylib)" OFF)
option(AXZ_BUILD_CLI      "Build the standalone axz CLI tool" ON)
option(AXZ_BUILD_TESTS    "Build the C unit & fuzz test suite" ON)
option(AXZ_BUILD_BENCH    "Build the C benchmark suite" ON)
option(AXZ_BUILD_EXAMPLES "Build C usage examples" ON)

set(AXZ_SOURCES
    c/src/axz_simd.c
    c/src/axz_transforms.c
    c/src/axz_codec.c
    c/src/axz_archive.c
)

if(AXZ_BUILD_SHARED)
    add_library(axz SHARED ${AXZ_SOURCES})
    target_compile_definitions(axz
        PUBLIC  AXZ_SHARED
        PRIVATE AXZ_BUILD_SHARED
    )
    set_target_properties(axz PROPERTIES
        C_VISIBILITY_PRESET hidden
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
    )
else()
    add_library(axz STATIC ${AXZ_SOURCES})
endif()

add_library(axz::axz ALIAS axz)

target_compile_features(axz PUBLIC c_std_11)
target_include_directories(axz
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/c/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/c/src
)

if(MSVC)
    target_compile_options(axz PRIVATE /W4 /O2 /utf-8)
    target_compile_definitions(axz PRIVATE _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(axz PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
endif()

if(NOT WIN32)
    find_package(Threads REQUIRED)
    target_link_libraries(axz PUBLIC Threads::Threads)
endif()

if(AXZ_BUILD_CLI)
    add_executable(axz_cli c/cli/main.c)
    set_target_properties(axz_cli PROPERTIES OUTPUT_NAME axz)
    target_link_libraries(axz_cli PRIVATE axz)
    if(MSVC)
        target_compile_options(axz_cli PRIVATE /W4 /O2 /utf-8)
        target_compile_definitions(axz_cli PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(axz_cli PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
    endif()
endif()

if(AXZ_BUILD_TESTS AND BUILD_TESTING)
    add_executable(test_axz tests/test_axz.c)
    target_link_libraries(test_axz PRIVATE axz)
    if(MSVC)
        target_compile_options(test_axz PRIVATE /W4 /O2 /utf-8)
        target_compile_definitions(test_axz PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(test_axz PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
    endif()
    add_test(NAME axz_c_suite COMMAND test_axz)
endif()

if(AXZ_BUILD_BENCH)
    add_executable(bench_axz bench/bench_axz.c)
    target_link_libraries(bench_axz PRIVATE axz)
    if(UNIX)
        target_link_libraries(bench_axz PRIVATE m)
    endif()
    if(MSVC)
        target_compile_options(bench_axz PRIVATE /W4 /O2 /utf-8)
        target_compile_definitions(bench_axz PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(bench_axz PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
    endif()
endif()

if(AXZ_BUILD_EXAMPLES)
    add_executable(example_basic examples/basic.c)
    target_link_libraries(example_basic PRIVATE axz)
endif()

configure_file(axz.pc.in "${CMAKE_CURRENT_BINARY_DIR}/axz.pc" @ONLY)

install(TARGETS axz
    EXPORT axzTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
if(AXZ_BUILD_CLI)
    install(TARGETS axz_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(FILES c/include/axz.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/axz.pc" DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
install(EXPORT axzTargets
    FILE axzTargets.cmake
    NAMESPACE axz::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/axz
)
