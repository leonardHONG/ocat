cmake_minimum_required(VERSION 3.26)
project(ocat VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(OCAT_ENABLE_CUDA "Build CUDA kernel targets" ON)
option(OCAT_BUILD_TESTS "Build C++ tests" OFF)

add_library(ocat_core STATIC
  cpp/src/types.cpp
  cpp/src/artifact/artifact_file.cpp
  cpp/src/artifact/artifact_path.cpp
  cpp/src/artifact/artifact_loader.cpp
  cpp/src/artifact/json.cpp
  cpp/src/artifact/safetensors.cpp
  cpp/src/artifact/sha256.cpp
  cpp/src/artifact/weight_plan.cpp
  cpp/src/cublaslt_backend.cpp
  cpp/src/cuda_kernel_executor.cpp
  cpp/src/execution_planner.cpp
  cpp/src/kernel_registry.cpp
  cpp/src/memory_pool.cpp
  cpp/src/kv_cache.cpp
  cpp/src/scheduler.cpp
  cpp/src/sampler.cpp
  cpp/src/cuda_graph.cpp
  cpp/src/model_runner.cpp
  cpp/src/weight_loader.cpp
  cpp/src/engine.cpp
)
target_include_directories(ocat_core PUBLIC cpp/include kernels/include)
target_include_directories(ocat_core PRIVATE cpp/src kernels)

if(OCAT_ENABLE_CUDA)
  find_package(CUDAToolkit 11.8 REQUIRED)
  set(OCAT_USING_DEFAULT_CUDA_ARCHS OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
     CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89")
    set(OCAT_USING_DEFAULT_CUDA_ARCHS ON)
  endif()
  enable_language(CUDA)

  if(OCAT_USING_DEFAULT_CUDA_ARCHS)
    set(OCAT_CUDA_ARCHS 80 86 89)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.0)
      list(APPEND OCAT_CUDA_ARCHS 90a)
    endif()
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
      list(APPEND OCAT_CUDA_ARCHS 100 120)
    endif()
  else()
    set(OCAT_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
  endif()
  set_target_properties(ocat_core PROPERTIES
    CUDA_ARCHITECTURES "${OCAT_CUDA_ARCHS}"
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON)

  target_compile_definitions(ocat_core PUBLIC OCAT_ENABLE_CUDA=1)
  target_sources(ocat_core PRIVATE
    kernels/smoke/smoke.cu
    kernels/basic/basic.cu
    kernels/rmsnorm/rmsnorm.cu
    kernels/rope/rope.cu
    kernels/silu_mul/silu_mul.cu
    kernels/attention/attention.cu
    kernels/sampling/sampling.cu
  )
  target_link_libraries(ocat_core PUBLIC CUDA::cudart CUDA::cublasLt)

  add_executable(ocat_run tools/ocat_run.cpp)
  target_link_libraries(ocat_run PRIVATE ocat_core)
  set_target_properties(ocat_run PROPERTIES OUTPUT_NAME ocat-run)
else()
  target_compile_definitions(ocat_core PUBLIC OCAT_ENABLE_CUDA=0)
endif()

if(OCAT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()
