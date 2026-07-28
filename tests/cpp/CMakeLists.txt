add_executable(test_execution_plan test_execution_plan.cpp)
target_link_libraries(test_execution_plan PRIVATE ocat_core)
add_test(NAME execution_plan COMMAND test_execution_plan)

add_executable(test_artifact_loader test_artifact_loader.cpp)
target_include_directories(test_artifact_loader PRIVATE
  ${PROJECT_SOURCE_DIR}/cpp/src)
target_link_libraries(test_artifact_loader PRIVATE ocat_core)
add_test(NAME artifact_loader COMMAND test_artifact_loader)

if(OCAT_ENABLE_CUDA)
  add_executable(test_cuda_runtime test_cuda_runtime.cu)
  set_target_properties(test_cuda_runtime PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON)
  target_include_directories(test_cuda_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}/kernels)
  target_link_libraries(test_cuda_runtime PRIVATE ocat_core)
  add_test(NAME cuda_runtime COMMAND test_cuda_runtime)
  set_tests_properties(cuda_runtime PROPERTIES SKIP_RETURN_CODE 77)

  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_executable(test_engine_smoke test_engine_smoke.cpp)
  target_link_libraries(test_engine_smoke PRIVATE ocat_core)
  add_test(
    NAME engine_smoke
    COMMAND ${Python3_EXECUTABLE}
            ${PROJECT_SOURCE_DIR}/tests/python/run_engine_smoke.py
            --runner $<TARGET_FILE:test_engine_smoke>)
  set_tests_properties(engine_smoke PROPERTIES
    ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/python"
    SKIP_RETURN_CODE 77)
endif()
