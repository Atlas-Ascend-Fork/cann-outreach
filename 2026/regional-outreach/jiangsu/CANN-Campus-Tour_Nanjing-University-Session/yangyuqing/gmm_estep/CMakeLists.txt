cmake_minimum_required(VERSION 3.15)
project(gmm_estep CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# per-compiler SIMD/optimization flags
if(MSVC)
  set(GMM_SIMD_FLAGS /O2 /arch:AVX2)
else()
  set(GMM_SIMD_FLAGS -O3 -mavx2 -mfma)
endif()

add_library(gmm_estep_core STATIC
  op_kernel/gmm_estep.cpp
  op_host/gmm_estep_tiling.cpp)
target_include_directories(gmm_estep_core PUBLIC op_kernel op_host)
target_compile_options(gmm_estep_core PRIVATE ${GMM_SIMD_FLAGS})

add_executable(gmm_estep_bench scripts/gmm_estep_bench.cpp)
target_link_libraries(gmm_estep_bench PRIVATE gmm_estep_core)
target_compile_options(gmm_estep_bench PRIVATE ${GMM_SIMD_FLAGS})
