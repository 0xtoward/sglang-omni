cmake_minimum_required(VERSION 3.16)
project(cpu_asr_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED SHERPA_ONNX_ROOT)
  message(FATAL_ERROR "Pass -DSHERPA_ONNX_ROOT=/path/to/sherpa-onnx-shared")
endif()

add_executable(cpu_asr_server cpu_asr_server.cpp)
add_executable(test_postprocess test_postprocess.cpp)
target_include_directories(test_postprocess PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

target_include_directories(cpu_asr_server PRIVATE
  "${SHERPA_ONNX_ROOT}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}")

find_library(SHERPA_C_API_LIB
  NAMES sherpa-onnx-c-api
  PATHS "${SHERPA_ONNX_ROOT}"
  PATH_SUFFIXES lib bin
  NO_DEFAULT_PATH
  REQUIRED)

find_library(ONNXRUNTIME_LIB
  NAMES onnxruntime
  PATHS "${SHERPA_ONNX_ROOT}"
  PATH_SUFFIXES lib bin
  NO_DEFAULT_PATH)

target_link_libraries(cpu_asr_server PRIVATE "${SHERPA_C_API_LIB}")
if(ONNXRUNTIME_LIB)
  target_link_libraries(cpu_asr_server PRIVATE "${ONNXRUNTIME_LIB}")
elseif(NOT WIN32)
  message(FATAL_ERROR "libonnxruntime not found under ${SHERPA_ONNX_ROOT}")
endif()

if(WIN32)
  target_link_libraries(cpu_asr_server PRIVATE ws2_32)
  target_compile_options(cpu_asr_server PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8 /W3 /O2 /arch:AVX2>)
  target_compile_options(test_postprocess PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/utf-8 /W3 /O2>)
elseif(APPLE)
  target_link_libraries(cpu_asr_server PRIVATE pthread "-framework Accelerate")
  target_compile_definitions(cpu_asr_server PRIVATE SGL_USE_ACCELERATE)
  target_compile_options(cpu_asr_server PRIVATE -Wall -Wextra -O3)
  target_compile_options(test_postprocess PRIVATE -Wall -Wextra -O2)
  set_target_properties(cpu_asr_server PROPERTIES
    BUILD_RPATH "${SHERPA_ONNX_ROOT}/lib"
    INSTALL_RPATH "@loader_path"
  )
else()
  target_link_libraries(cpu_asr_server PRIVATE pthread)
  target_compile_options(cpu_asr_server PRIVATE -Wall -Wextra -O3)
  set_target_properties(cpu_asr_server PROPERTIES
    BUILD_RPATH "${SHERPA_ONNX_ROOT}/lib"
    INSTALL_RPATH "$ORIGIN"
  )
endif()
