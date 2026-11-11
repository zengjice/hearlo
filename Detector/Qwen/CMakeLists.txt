set(HEARLO_GGML_ROOT "" CACHE PATH "Prepared llama.cpp/ggml source headers and license")
set(HEARLO_GGML_LIBRARY_DIR "" CACHE PATH "Prepared GGML Metal libraries with embedded Metal kernels")
foreach(required "${HEARLO_GGML_ROOT}/ggml/include/ggml.h" "${HEARLO_GGML_ROOT}/LICENSE"
        "${HEARLO_GGML_LIBRARY_DIR}/libggml-base.0.dylib" "${HEARLO_GGML_LIBRARY_DIR}/libggml-metal.0.dylib"
        "${HEARLO_QWEN_MODEL_DIR}/qwen-encoder.bin" "${HEARLO_QWEN_MODEL_DIR}/qwen-frontend.bin"
        "${HEARLO_QWEN_MODEL_DIR}/qwen-head.onnx" "${HEARLO_QWEN_MODEL_DIR}/qwen-model.json"
        "${HEARLO_QWEN_MODEL_DIR}/QWEN-NOTICES.txt")
    if(NOT EXISTS "${required}")
        message(FATAL_ERROR "Missing native Qwen dependency: ${required}")
    endif()
endforeach()
add_library(HearloQwenMetal STATIC QwenDetector.cpp MetalEncoder.cpp)
target_include_directories(HearloQwenMetal PRIVATE "${HEARLO_GGML_ROOT}/ggml/include")
target_link_libraries(HearloQwenMetal PUBLIC HearloONNXRuntime
    "${HEARLO_GGML_LIBRARY_DIR}/libggml-metal.0.dylib" "${HEARLO_GGML_LIBRARY_DIR}/libggml-base.0.dylib" "-framework Accelerate")
target_compile_definitions(HearloQwenMetal PRIVATE ACCELERATE_NEW_LAPACK)
target_compile_options(HearloQwenMetal PRIVATE -Wall -Wextra -Werror)
configure_file("${HEARLO_GGML_ROOT}/LICENSE" "${CMAKE_CURRENT_BINARY_DIR}/GGML-LICENSE.txt" COPYONLY)
set(qwen_resources "${CMAKE_CURRENT_BINARY_DIR}/GGML-LICENSE.txt")
foreach(name qwen-encoder.bin qwen-frontend.bin qwen-head.onnx qwen-model.json QWEN-NOTICES.txt)
    list(APPEND qwen_resources "${HEARLO_QWEN_MODEL_DIR}/${name}")
endforeach()
set(qwen_resources "${qwen_resources}" PARENT_SCOPE)
set(qwen_runtime "${HEARLO_GGML_LIBRARY_DIR}/libggml-metal.0.dylib" "${HEARLO_GGML_LIBRARY_DIR}/libggml-base.0.dylib" PARENT_SCOPE)
add_executable(qwen-native-probe ../../Tests/QwenNativeProbe.cpp)
target_link_libraries(qwen-native-probe PRIVATE HearloQwenMetal)
