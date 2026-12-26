cmake_minimum_required(VERSION 3.18)
project(neuralbench_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Support Turing (T4=75), Ampere (A100=80, RTX30xx=86), Ada (L4/RTX4090=89), Hopper (H100=90)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")
endif()

find_package(CUDAToolkit REQUIRED)

add_library(neuralbench_cuda SHARED
  src/sgemm_kernels.cu
  src/fused_ops.cu
  src/transpose_and_bw.cu
  src/neuralbench_cuda_api.cu
)

target_include_directories(neuralbench_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(neuralbench_cuda PUBLIC CUDA::cudart CUDA::cublas)
target_compile_options(neuralbench_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-Wall>
)

set_target_properties(neuralbench_cuda PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/../build"
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/../build"
)

add_executable(test_cuda_kernels tests/test_cuda_kernels.cu)
target_link_libraries(test_cuda_kernels PRIVATE neuralbench_cuda)
