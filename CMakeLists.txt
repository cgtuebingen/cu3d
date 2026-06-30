CMAKE_MINIMUM_REQUIRED(VERSION 3.25.2 FATAL_ERROR)

project (CU3D
  VERSION 0.1.0
  LANGUAGES CXX CUDA
)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED TRUE)
set(CMAKE_CUDA_STANDARD_REQUIRED TRUE)

# CUDA toolkit version 12 required for C++20 support
find_package(CUDAToolkit 12 REQUIRED)

# CMake does not reject g++9 which only has incomplete experimental support for C++20
if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU" OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
    if (CMAKE_CXX_COMPILER_VERSION VERSION_LESS 10)
        message(FATAL_ERROR "GCC or Clang version 10 or higher required for C++20 support!")
    endif()
else()
    message(WARNING "Compilation has only been tested with GCC and Clang.")
endif()

# glog requires libunwind but does not look in the libunwind folder containing LLVM's version.
# This is a workaround for using e.g. libunwind-18-dev on Ubuntu 24.04.
find_path (Unwind_INCLUDE_DIR NAMES unwind.h libunwind.h PATH_SUFFIXES libunwind DOC "unwind include directory")
find_package(glog REQUIRED)

# optional (required for nanobind bindings)
find_package(Python 3.8 COMPONENTS Interpreter Development.Module)

if (Python_FOUND)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
      OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR)
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")

    find_package(nanobind CONFIG)
endif()


# Set a default configuration if none was specified
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "No release type specified. Setting to 'Release'.")
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo")
endif()

message(STATUS "CMAKE_BUILD_TYPE: ${CMAKE_BUILD_TYPE}")


# Configure CUDA architectures to compile for
if (NOT DEFINED CU3D_CUDA_ARCHITECTURES)
  if (DEFINED ENV{TORCH_CUDA_ARCH_LIST})
    message(STATUS "Parsing TORCH_CUDA_ARCH_LIST: $ENV{TORCH_CUDA_ARCH_LIST}")
    string(REPLACE "." "" TORCH_CUDA_ARCHITECTURES $ENV{TORCH_CUDA_ARCH_LIST})
    string(REPLACE "  " " " TORCH_CUDA_ARCHITECTURES ${TORCH_CUDA_ARCHITECTURES})
    string(REPLACE " " "-real " TORCH_CUDA_ARCHITECTURES "${TORCH_CUDA_ARCHITECTURES} ")
    string(REPLACE "+PTX-real" " " TORCH_CUDA_ARCHITECTURES ${TORCH_CUDA_ARCHITECTURES})
    string(REPLACE " " ";" TORCH_CUDA_ARCHITECTURES ${TORCH_CUDA_ARCHITECTURES})
    set(CU3D_CUDA_ARCHITECTURES ${TORCH_CUDA_ARCHITECTURES} CACHE STRING "CUDA architecture(s) to compile for.")
  else()
    # adjust this based on your available GPUs
    # see https://developer.nvidia.com/cuda-gpus
    # 6.1 - 1080Ti
    # 7.0 - V100
    # 7.5 - 2080Ti
    # 8.6 - 3090
    # 8.9 - 4090
    # 9.0 - H100
    # the following are also allowed:
    # all-major
    # native
    set(CU3D_CUDA_ARCHITECTURES all-major CACHE STRING "CUDA architecture(s) to compile for.")
    mark_as_advanced(CMAKE_CUDA_ARCHITECTURES)
    # set_property(CACHE CU3D_CUDA_ARCHITECTURES PROPERTY STRINGS "all-major" "native" "61" "70" "75" "86" "89" "90")
  endif()
endif()

set(CMAKE_CUDA_ARCHITECTURES ${CU3D_CUDA_ARCHITECTURES} CACHE STRING "CUDA architecture(s) to compile for." FORCE)
message(STATUS "CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")


# Set CUDA flags based on build type
set(CMAKE_CUDA_FLAGS "--expt-relaxed-constexpr")
if (CMAKE_BUILD_TYPE MATCHES "Debug")
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G -g")
else()
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()

message(STATUS "CMAKE_CUDA_FLAGS: ${CMAKE_CUDA_FLAGS}")


# make compile commands available to clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# don't hide the include paths in a separate file
set(CMAKE_CUDA_USE_RESPONSE_FILE_FOR_INCLUDES OFF)

include_directories("${CMAKE_CURRENT_SOURCE_DIR}/include")

add_library(libCU3D SHARED)
target_sources(libCU3D PRIVATE
    "src/cpu_structs.cpp"
    "src/mesh.cu"
    "src/kd_tree.cu"
    "src/point_cloud.cu"
    "src/metrics.cu"
    )
target_sources(libCU3D INTERFACE
    "include/cu3d/utils.cuh"
    "include/cu3d/basic_structs.h"
    "include/cu3d/cpu_structs.h"
    "include/cu3d/gpu_structs.cuh"
    "include/cu3d/mesh.cuh"
    "include/cu3d/kd_tree.cuh"
    "include/cu3d/point_cloud.cuh"
    "include/cu3d/cub_wrapper.cuh"
    "include/cu3d/prng.cuh"
    "include/cu3d/device_inline.cuh"
    "include/cu3d/metrics.cuh"
    )
target_link_libraries(libCU3D PUBLIC CUDA::curand glog::glog)

set_target_properties(libCU3D PROPERTIES OUTPUT_NAME cu3d)

if (nanobind_FOUND)
    message(STATUS "building nanobind module")
    nanobind_add_module(cu3d NB_STATIC NOMINSIZE "src/cu3d_nanobind.cu")
    target_link_libraries(cu3d PRIVATE libCU3D)
    nanobind_add_stub(cu3d_stub MODULE cu3d OUTPUT cu3d.pyi MARKER_FILE py.typed DEPENDS cu3d)

    if (PY_BUILD_CMAKE_MODULE_NAME)
        message(STATUS "configuring python module installation")
        set_property(TARGET cu3d APPEND PROPERTY INSTALL_RPATH "$ORIGIN")
        install(TARGETS libCU3D cu3d
            EXCLUDE_FROM_ALL
            COMPONENT python_modules
            DESTINATION ${PY_BUILD_CMAKE_MODULE_NAME})
        install(FILES ${CMAKE_BINARY_DIR}/py.typed ${CMAKE_BINARY_DIR}/cu3d.pyi
            EXCLUDE_FROM_ALL
            COMPONENT python_modules
            DESTINATION ${PY_BUILD_CMAKE_MODULE_NAME})
    endif()
else()
    message(STATUS "nanobind not found. Not building the python module.")
endif()
