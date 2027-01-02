# Library to train MadNIS flows and to sample from them in C, C++ and Fortran. It needs neither python nor torch.
#   cmake -S interfaces -B build && cmake --build build && cmake --install build --prefix FOLDER
# In another CMake project, use add_subdirectory or FetchContent, and link to madnis::madnis for C and
# C++, or madnis::fortran.
cmake_minimum_required(VERSION 3.16)
# PROJECT_IS_TOP_LEVEL needs version 3.21
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(madnis_top_level ON)
else()
    set(madnis_top_level OFF)
endif()
project(madnis LANGUAGES CXX)

option(BUILD_SHARED_LIBS "Build a shared library" ON)
set(MADNIS_ARCH "native" CACHE STRING "CPU architecture for -march on x86, e.g. x86-64-v3 for all CPUs with AVX2")
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()
include(GNUInstallDirs)
find_package(Threads REQUIRED)
set(source ${CMAKE_CURRENT_SOURCE_DIR}/../madnis/native)

add_library(madnis ${source}/kernels.cpp)
add_library(madnis::madnis ALIAS madnis)
target_compile_features(madnis PUBLIC cxx_std_17)
# the same options as in setup.py
target_compile_options(madnis PRIVATE
    -O3 -ffp-contract=fast -fno-math-errno -fno-trapping-math -fno-strict-aliasing -fvisibility=hidden)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND MADNIS_ARCH)
    target_compile_options(madnis PRIVATE -march=${MADNIS_ARCH})
endif()
target_include_directories(madnis PUBLIC
    $<BUILD_INTERFACE:${source}> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(madnis PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(madnis PROPERTIES POSITION_INDEPENDENT_CODE ON INSTALL_NAME_DIR "@rpath")
install(TARGETS madnis)
install(FILES ${source}/madnis.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

include(CheckLanguage)
check_language(Fortran)
if(CMAKE_Fortran_COMPILER)
    enable_language(Fortran)
    add_library(madnis_fortran fortran/madnis.f90)
    add_library(madnis::fortran ALIAS madnis_fortran)
    set_target_properties(madnis_fortran PROPERTIES
        POSITION_INDEPENDENT_CODE ON Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/modules)
    target_include_directories(madnis_fortran PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/modules> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    target_link_libraries(madnis_fortran PUBLIC madnis)
    # finds the other library in the same folder after the installation
    set_target_properties(madnis_fortran PROPERTIES INSTALL_RPATH "$<IF:$<PLATFORM_ID:Darwin>,@loader_path,$ORIGIN>")
    install(TARGETS madnis_fortran)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/modules/madnis.mod DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

option(MADNIS_EXAMPLES "Build the examples" ${madnis_top_level})
if(MADNIS_EXAMPLES)
    foreach(name train example)
        add_executable(${name}_cpp examples/${name}.cpp)
        target_link_libraries(${name}_cpp PRIVATE madnis)
        if(CMAKE_Fortran_COMPILER)
            add_executable(${name}_fortran examples/${name}.f90)
            target_link_libraries(${name}_fortran PRIVATE madnis_fortran)
        endif()
    endforeach()
endif()
