cmake_minimum_required(VERSION 3.26)
project(ocat VERSION 0.0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(OCAT_ENABLE_CUDA "Build CUDA kernel targets" ON)
option(OCAT_BUILD_TESTS "Build C++ tests" OFF)

add_library(ocat_core STATIC
  cpp/src/types.cpp
  cpp/src/execution_planner.cpp
  cpp/src/memory_pool.cpp
  cpp/src/kv_cache.cpp
  cpp/src/scheduler.cpp
  cpp/src/sampler.cpp
  cpp/src/cuda_graph.cpp
  cpp/src/model_runner.cpp
  cpp/src/engine.cpp
)
target_include_directories(ocat_core PUBLIC cpp/include kernels/include)

if(OCAT_ENABLE_CUDA)
  # Safe floor for the compiler probe; the real list is set per-target below.
  set(CMAKE_CUDA_ARCHITECTURES 89)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  find_package(CUDAToolkit REQUIRED)

  # 89: Ada · 90a: Hopper (wgmma/TMA) · 100: datacenter Blackwell ·
  # 120: GeForce/RTX PRO Blackwell. The four families are dispatched
  # separately at runtime (see ocat/types.h ArchFamily). Blackwell targets
  # need CUDA 12.8+, so the list is gated by toolkit version to keep the
  # sm_89 main line buildable on older toolkits.
  set(OCAT_CUDA_ARCHS 89 90a)
  if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
    list(APPEND OCAT_CUDA_ARCHS 100 120)
  else()
    message(WARNING
      "CUDA ${CUDAToolkit_VERSION} < 12.8: building without Blackwell "
      "(sm_100/sm_120) targets")
  endif()
  set_target_properties(ocat_core PROPERTIES
    CUDA_ARCHITECTURES "${OCAT_CUDA_ARCHS}")

  # Toolchain smoke test: keeps the arch list verified by every build instead
  # of by the first real kernel. Per-op kernel sources are added here as they
  # are implemented.
  target_sources(ocat_core PRIVATE kernels/smoke/smoke.cu)
  target_link_libraries(ocat_core PUBLIC CUDA::cudart CUDA::cublasLt)
endif()

if(OCAT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests/cpp)
endif()
