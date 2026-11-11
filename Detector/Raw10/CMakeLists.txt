cmake_minimum_required(VERSION 3.24)
project(HearloRaw10 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(HEARLO_ONNXRUNTIME_ROOT "" CACHE PATH "Installed ONNX Runtime headers, library and notices")
set(HEARLO_KNF_ROOT "" CACHE PATH "Installed kaldi-native-fbank include and lib directory")
set(HEARLO_RAW10_MODEL "" CACHE FILEPATH "Validated Raw10Frame.onnx")
foreach(path
    "${HEARLO_ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h"
    "${HEARLO_ONNXRUNTIME_ROOT}/lib/libonnxruntime.1.dylib"
    "${HEARLO_ONNXRUNTIME_ROOT}/LICENSE"
    "${HEARLO_ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt"
    "${HEARLO_KNF_ROOT}/include/kaldi-native-fbank/csrc/online-feature.h"
    "${HEARLO_KNF_ROOT}/lib/libkaldi-native-fbank-core.dylib"
    "${HEARLO_RAW10_MODEL}")
    if(NOT EXISTS "${path}")
        message(FATAL_ERROR "Raw10 dependency is missing: ${path}")
    endif()
endforeach()
add_library(HearloRaw10 STATIC Raw10Worker.cpp)
target_include_directories(HearloRaw10 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(HearloRaw10 SYSTEM PUBLIC "${HEARLO_ONNXRUNTIME_ROOT}/include" "${HEARLO_KNF_ROOT}/include")
target_link_libraries(HearloRaw10 PUBLIC "${HEARLO_ONNXRUNTIME_ROOT}/lib/libonnxruntime.1.dylib"
    "${HEARLO_KNF_ROOT}/lib/libkaldi-native-fbank-core.dylib")
target_compile_options(HearloRaw10 PRIVATE -Wall -Wextra -Werror)
enable_testing()
add_executable(raw10-policy-tests ../../Tests/Raw10DecisionPolicyTests.cpp)
target_include_directories(raw10-policy-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(raw10-policy-tests PRIVATE -Wall -Wextra -Werror)
add_test(NAME raw10-policy COMMAND raw10-policy-tests)
add_executable(raw10-worker-tests ../../Tests/Raw10WorkerStateTests.cpp)
target_link_libraries(raw10-worker-tests PRIVATE HearloRaw10)
target_compile_options(raw10-worker-tests PRIVATE -Wall -Wextra -Werror)
add_test(NAME raw10-worker-state COMMAND raw10-worker-tests "${HEARLO_RAW10_MODEL}")
add_executable(raw10-replay ../../Tools/AcousticBaseline/Raw10Replay.cpp)
target_link_libraries(raw10-replay PRIVATE HearloRaw10)
target_compile_options(raw10-replay PRIVATE -Wall -Wextra -Werror)
