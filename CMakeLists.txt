# Linux build of the engine-independent core, its tests and the simulator.
# The Windows plugin is built by tools/build_plugin.py (MSVC, natively or under Wine).
cmake_minimum_required(VERSION 3.20)
project(ImmersiveWalkCore LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
set(ORT_INCLUDE "" CACHE PATH "Directory containing onnxruntime_c_api.h")
add_library(iw_core STATIC src/core/skeleton.cc src/core/ardy.cc src/core/controller.cc src/core/moves.cc src/core/style.cc
  src/core/ground.cc src/core/posture.cc src/core/retarget.cc src/core/runtime.cc src/core/worker.cc src/core/prompts.cc
  src/core/tokenizer.cc)
target_include_directories(iw_core PUBLIC include)
target_include_directories(iw_core SYSTEM PRIVATE ${ORT_INCLUDE})
target_compile_options(iw_core PRIVATE -Wall -Wextra)
find_package(Threads REQUIRED)
target_link_libraries(iw_core PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)
enable_testing()
add_executable(core_test tests/core_test.cc)
target_link_libraries(core_test PRIVATE iw_core)
add_test(NAME core COMMAND core_test)
# Needs the ARDY graphs and an ONNX Runtime library: see README.
add_executable(sim tests/sim.cc)
target_link_libraries(sim PRIVATE iw_core)
