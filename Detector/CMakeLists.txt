# Opt-in until the model and the complete application path pass acceptance.
# Dependencies are prepared explicitly; configuring never downloads anything.
set(HEARLO_ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime 1.31.0 headers, lib and notices")
set(HEARLO_ACOUSTIC_MODEL_DIR "" CACHE PATH "Selected experimental acoustic model and metadata")
set(HEARLO_ACOUSTIC_MODEL_KIND "legacy-tcn" CACHE STRING "Detector backend: legacy-tcn, raw10 or mfa-linear")
set_property(CACHE HEARLO_ACOUSTIC_MODEL_KIND PROPERTY STRINGS legacy-tcn raw10 mfa-linear)
if(NOT HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "legacy-tcn" AND NOT HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10" AND NOT HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
    message(FATAL_ERROR "Unknown HEARLO_ACOUSTIC_MODEL_KIND")
endif()
foreach(required
        "${HEARLO_ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h"
        "${HEARLO_ONNXRUNTIME_ROOT}/lib/libonnxruntime.1.dylib"
        "${HEARLO_ONNXRUNTIME_ROOT}/LICENSE"
        "${HEARLO_ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt"
        "${HEARLO_ACOUSTIC_MODEL_DIR}/filler.onnx"
        "${HEARLO_ACOUSTIC_MODEL_DIR}/model.json")
    if(NOT EXISTS "${required}")
        message(FATAL_ERROR "Detector dependency is missing: ${required}")
    endif()
endforeach()

add_library(HearloONNXRuntime SHARED IMPORTED)
set_target_properties(HearloONNXRuntime PROPERTIES
    IMPORTED_LOCATION "${HEARLO_ONNXRUNTIME_ROOT}/lib/libonnxruntime.1.dylib"
    INTERFACE_INCLUDE_DIRECTORIES "${HEARLO_ONNXRUNTIME_ROOT}/include")
add_library(HearloAcousticDetector STATIC AcousticDetector.cpp)
target_include_directories(HearloAcousticDetector PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(HearloAcousticDetector PUBLIC HearloAudioCore HearloONNXRuntime)
target_compile_options(HearloAcousticDetector PRIVATE -Wall -Wextra -Werror)
set(detector_backend HearloAcousticDetector)
if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10" OR HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
    set(HEARLO_KNF_ROOT "" CACHE PATH "Installed kaldi-native-fbank1.22.3 include and lib")
    get_filename_component(knf_parent "${HEARLO_KNF_ROOT}" DIRECTORY)
    set(knf_runtime "${HEARLO_KNF_ROOT}/lib/libkaldi-native-fbank-core.dylib")
    set(knf_license "${knf_parent}/kaldi_native_fbank-1.22.3.dist-info/licenses/LICENSE")
    foreach(required "${HEARLO_KNF_ROOT}/include/kaldi-native-fbank/csrc/online-feature.h" "${knf_runtime}" "${knf_license}")
        if(NOT EXISTS "${required}")
            message(FATAL_ERROR "Raw10 dependency is missing: ${required}")
        endif()
    endforeach()
endif()
if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10")
    add_library(HearloRaw10 STATIC Raw10/Raw10Worker.cpp)
    target_include_directories(HearloRaw10 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/Raw10")
    target_include_directories(HearloRaw10 SYSTEM PUBLIC "${HEARLO_KNF_ROOT}/include")
    target_link_libraries(HearloRaw10 PUBLIC HearloONNXRuntime "${knf_runtime}")
    target_compile_options(HearloRaw10 PRIVATE -Wall -Wextra -Werror)
    set(detector_backend HearloRaw10)
elseif(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
    add_library(HearloMfaLinear STATIC AnchoredMfcc/MfaLinearDetector.cpp)
    target_include_directories(HearloMfaLinear PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/AnchoredMfcc")
    target_include_directories(HearloMfaLinear SYSTEM PUBLIC "${HEARLO_KNF_ROOT}/include")
    target_link_libraries(HearloMfaLinear PUBLIC HearloONNXRuntime "${knf_runtime}")
    target_compile_options(HearloMfaLinear PRIVATE -Wall -Wextra -Werror)
    set(detector_backend HearloMfaLinear)
endif()

set(HEARLO_QWEN_MODEL_DIR "" CACHE PATH "Optional bundled Qwen Metal trial model")
if(HEARLO_QWEN_MODEL_DIR)
    if(NOT HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
        message(FATAL_ERROR "Dual-model trial requires the Chinese mfa-linear baseline")
    endif()
    add_subdirectory(Qwen)
endif()

add_library(HearloDetectorProtocol STATIC DetectorProtocol.mm)
target_include_directories(HearloDetectorProtocol PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(HearloDetectorProtocol PUBLIC "-framework Foundation")
target_compile_options(HearloDetectorProtocol PRIVATE -fobjc-arc -Wall -Wextra -Werror)

add_library(HearloDetectorClient STATIC DetectorClient.mm)
target_link_libraries(HearloDetectorClient PUBLIC HearloDetectorProtocol)
target_compile_options(HearloDetectorClient PRIVATE -fobjc-arc -Wall -Wextra -Werror)

add_executable(detector-resource-tests ../Tests/DetectorResourceTests.mm)
target_link_libraries(detector-resource-tests PRIVATE HearloDetectorProtocol)
target_compile_options(detector-resource-tests PRIVATE -fobjc-arc -Wall -Wextra -Werror)
add_test(NAME detector-resources COMMAND detector-resource-tests)
set_tests_properties(detector-resources PROPERTIES TIMEOUT 15)

add_library(HearloDetectorPipeline STATIC DetectorPipeline.cpp)
target_link_libraries(HearloDetectorPipeline PUBLIC HearloDetectorClient HearloAudioCore)
target_compile_options(HearloDetectorPipeline PRIVATE -Wall -Wextra -Werror)

set(detector_resources
    "${HEARLO_ACOUSTIC_MODEL_DIR}/filler.onnx"
    "${HEARLO_ACOUSTIC_MODEL_DIR}/model.json"
    "${HEARLO_ONNXRUNTIME_ROOT}/LICENSE"
    "${HEARLO_ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt")
set(detector_runtime "${HEARLO_ONNXRUNTIME_ROOT}/lib/libonnxruntime.1.dylib")
if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10" OR HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
    configure_file("${knf_license}" "${CMAKE_CURRENT_BINARY_DIR}/kaldi-native-fbank-LICENSE" COPYONLY)
    list(APPEND detector_resources "${CMAKE_CURRENT_BINARY_DIR}/kaldi-native-fbank-LICENSE")
    list(APPEND detector_runtime "${knf_runtime}")
endif()
if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
    list(APPEND detector_resources "${HEARLO_ACOUSTIC_MODEL_DIR}/MODEL_NOTICES.txt")
endif()
list(APPEND detector_resources ${qwen_resources})
list(APPEND detector_runtime ${qwen_runtime})
set(HEARLO_DETECTOR_BUNDLE_FILES ${detector_resources} ${detector_runtime} PARENT_SCOPE)
set_source_files_properties(${detector_resources} PROPERTIES MACOSX_PACKAGE_LOCATION Resources)
set_source_files_properties(${detector_runtime} PROPERTIES MACOSX_PACKAGE_LOCATION Frameworks)
add_executable(HearloDetector MACOSX_BUNDLE main.mm ${detector_resources} ${detector_runtime})
target_link_libraries(HearloDetector PRIVATE ${detector_backend} HearloDetectorProtocol)
if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10")
    target_compile_definitions(HearloDetector PRIVATE HEARLO_RAW10_MODEL=1)
elseif(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
    target_compile_definitions(HearloDetector PRIVATE HEARLO_MFA_LINEAR_MODEL=1)
endif()
if(HEARLO_QWEN_MODEL_DIR)
    target_link_libraries(HearloDetector PRIVATE HearloQwenMetal)
    target_compile_definitions(HearloDetector PRIVATE HEARLO_QWEN_METAL=1)
endif()
target_compile_options(HearloDetector PRIVATE -fobjc-arc -Wall -Wextra -Werror)
set_target_properties(HearloDetector PROPERTIES
    BUNDLE_EXTENSION xpc
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist.in"
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "@executable_path/../Frameworks")

add_executable(acoustic-detector-replay ../Tests/AcousticDetectorReplay.cpp)
target_link_libraries(acoustic-detector-replay PRIVATE HearloAcousticDetector)
target_compile_options(acoustic-detector-replay PRIVATE -Wall -Wextra -Werror)

add_executable(acoustic-detector-state-tests ../Tests/AcousticDetectorStateTests.cpp)
target_link_libraries(acoustic-detector-state-tests PRIVATE HearloAcousticDetector)
target_compile_options(acoustic-detector-state-tests PRIVATE -Wall -Wextra -Werror)
if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "legacy-tcn")
    add_test(NAME acoustic-detector-state COMMAND acoustic-detector-state-tests "${HEARLO_ACOUSTIC_MODEL_DIR}/filler.onnx")
elseif(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10")
    add_executable(raw10-service-adapter-tests ../Tests/Raw10ServiceAdapterTests.cpp)
    target_link_libraries(raw10-service-adapter-tests PRIVATE HearloRaw10)
    target_compile_options(raw10-service-adapter-tests PRIVATE -Wall -Wextra -Werror)
    add_test(NAME raw10-service-adapter COMMAND raw10-service-adapter-tests "${HEARLO_ACOUSTIC_MODEL_DIR}/filler.onnx")
elseif(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
    add_executable(mfa-linear-detector-tests ../Tests/MfaLinearDetectorTests.cpp)
    target_link_libraries(mfa-linear-detector-tests PRIVATE HearloMfaLinear)
    target_compile_options(mfa-linear-detector-tests PRIVATE -Wall -Wextra -Werror)
    add_test(NAME mfa-linear-detector COMMAND mfa-linear-detector-tests "${HEARLO_ACOUSTIC_MODEL_DIR}/filler.onnx")
    add_executable(HearloPlaybackReplay MACOSX_BUNDLE ../Tests/Raw10PlaybackReplay.mm)
    target_link_libraries(HearloPlaybackReplay PRIVATE HearloDetectorPipeline HearloPlaybackWorker)
    target_compile_definitions(HearloPlaybackReplay PRIVATE HEARLO_MFA_LINEAR_MODEL=1)
    target_compile_options(HearloPlaybackReplay PRIVATE -fobjc-arc -Wall -Wextra -Werror)
    set_target_properties(HearloPlaybackReplay PROPERTIES
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/../Tests/PlaybackReplay-Info.plist.in")
    add_dependencies(HearloPlaybackReplay HearloDetector)
    set_property(TARGET HearloPlaybackReplay APPEND PROPERTY LINK_DEPENDS
        "$<TARGET_FILE:HearloDetector>" ${detector_resources} ${detector_runtime})
    add_custom_command(TARGET HearloPlaybackReplay POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "$<TARGET_BUNDLE_DIR:HearloDetector>"
            "$<TARGET_BUNDLE_DIR:HearloPlaybackReplay>/Contents/XPCServices/HearloDetector.xpc")
endif()

add_executable(HearloDetectorProbe MACOSX_BUNDLE ../Tests/DetectorClientProbe.mm)
target_link_libraries(HearloDetectorProbe PRIVATE HearloDetectorClient)
target_compile_options(HearloDetectorProbe PRIVATE -fobjc-arc -Wall -Wextra -Werror)
set_target_properties(HearloDetectorProbe PROPERTIES
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/../Tests/DetectorClientProbe-Info.plist.in")
add_dependencies(HearloDetectorProbe HearloDetector)
set_property(TARGET HearloDetectorProbe APPEND PROPERTY LINK_DEPENDS
    "$<TARGET_FILE:HearloDetector>" ${detector_resources} "${detector_runtime}")
add_custom_command(TARGET HearloDetectorProbe POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "$<TARGET_BUNDLE_DIR:HearloDetector>"
        "$<TARGET_BUNDLE_DIR:HearloDetectorProbe>/Contents/XPCServices/HearloDetector.xpc")

add_executable(HearloDetectorTimingProbe MACOSX_BUNDLE ../Tests/DetectorTimingProbe.mm)
target_link_libraries(HearloDetectorTimingProbe PRIVATE HearloDetectorClient)
target_compile_options(HearloDetectorTimingProbe PRIVATE -fobjc-arc -Wall -Wextra -Werror)
if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10")
    target_compile_definitions(HearloDetectorTimingProbe PRIVATE HEARLO_RAW10_MODEL=1)
elseif(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
    target_compile_definitions(HearloDetectorTimingProbe PRIVATE HEARLO_MFA_LINEAR_MODEL=1)
endif()
set_target_properties(HearloDetectorTimingProbe PROPERTIES
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/../Tests/DetectorTimingProbe-Info.plist.in")
add_dependencies(HearloDetectorTimingProbe HearloDetector)
set_property(TARGET HearloDetectorTimingProbe APPEND PROPERTY LINK_DEPENDS
    "$<TARGET_FILE:HearloDetector>" ${detector_resources} "${detector_runtime}")
add_custom_command(TARGET HearloDetectorTimingProbe POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "$<TARGET_BUNDLE_DIR:HearloDetector>"
        "$<TARGET_BUNDLE_DIR:HearloDetectorTimingProbe>/Contents/XPCServices/HearloDetector.xpc")

if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10")
    add_executable(HearloRaw10XPCReplay MACOSX_BUNDLE ../Tests/Raw10XPCReplay.mm)
    target_link_libraries(HearloRaw10XPCReplay PRIVATE HearloDetectorClient)
    target_compile_options(HearloRaw10XPCReplay PRIVATE -fobjc-arc -Wall -Wextra -Werror)
    set_target_properties(HearloRaw10XPCReplay PROPERTIES
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/../Tests/Raw10XPCReplay-Info.plist.in")
    add_dependencies(HearloRaw10XPCReplay HearloDetector)
    set_property(TARGET HearloRaw10XPCReplay APPEND PROPERTY LINK_DEPENDS
        "$<TARGET_FILE:HearloDetector>" ${detector_resources} ${detector_runtime})
    add_custom_command(TARGET HearloRaw10XPCReplay POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "$<TARGET_BUNDLE_DIR:HearloDetector>"
            "$<TARGET_BUNDLE_DIR:HearloRaw10XPCReplay>/Contents/XPCServices/HearloDetector.xpc")
    add_executable(HearloRaw10PlaybackReplay MACOSX_BUNDLE ../Tests/Raw10PlaybackReplay.mm)
    target_link_libraries(HearloRaw10PlaybackReplay PRIVATE HearloDetectorPipeline HearloPlaybackWorker)
    target_compile_options(HearloRaw10PlaybackReplay PRIVATE -fobjc-arc -Wall -Wextra -Werror)
    set_target_properties(HearloRaw10PlaybackReplay PROPERTIES
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/../Tests/Raw10PlaybackReplay-Info.plist.in")
    add_dependencies(HearloRaw10PlaybackReplay HearloDetector)
    set_property(TARGET HearloRaw10PlaybackReplay APPEND PROPERTY LINK_DEPENDS
        "$<TARGET_FILE:HearloDetector>" ${detector_resources} ${detector_runtime})
    add_custom_command(TARGET HearloRaw10PlaybackReplay POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_directory "$<TARGET_BUNDLE_DIR:HearloDetector>"
            "$<TARGET_BUNDLE_DIR:HearloRaw10PlaybackReplay>/Contents/XPCServices/HearloDetector.xpc")
endif()
