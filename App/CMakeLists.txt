find_program(HEARLO_XCRUN xcrun REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND "${HEARLO_XCRUN}" --sdk macosx --show-sdk-path
    OUTPUT_VARIABLE HEARLO_MACOS_SDK OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(HEARLO_APP "${CMAKE_BINARY_DIR}/Hearlo.app")
file(MAKE_DIRECTORY "${HEARLO_APP}/Contents/MacOS" "${HEARLO_APP}/Contents/Library/LaunchAgents"
    "${HEARLO_APP}/Contents/Resources")
configure_file(Resources/AppIcon.icns "${HEARLO_APP}/Contents/Resources/AppIcon.icns" COPYONLY)
set(HEARLO_QWEN_AVAILABLE OFF)
if(HEARLO_QWEN_MODEL_DIR)
    set(HEARLO_QWEN_AVAILABLE ON)
endif()
configure_file(Info.plist.in "${HEARLO_APP}/Contents/Info.plist" @ONLY)
configure_file(../Bridge/com.gravtice.hearlo.bridge.plist
    "${HEARLO_APP}/Contents/Library/LaunchAgents/com.gravtice.hearlo.bridge.plist" COPYONLY)

set(app_sources "${CMAKE_CURRENT_SOURCE_DIR}/HearloApp.swift" "${CMAKE_CURRENT_SOURCE_DIR}/AppModel.swift"
    "${CMAKE_CURRENT_SOURCE_DIR}/BridgeClient.swift" "${CMAKE_CURRENT_SOURCE_DIR}/RouteSettings.swift"
    "${CMAKE_CURRENT_SOURCE_DIR}/Diagnostics.swift" "${CMAKE_CURRENT_SOURCE_DIR}/SystemAudioPermission.swift"
    "${CMAKE_CURRENT_SOURCE_DIR}/LoginItem.swift" "${CMAKE_CURRENT_SOURCE_DIR}/EffectSampleExport.swift")

add_executable(HearloAudioPermission ../Tools/AudioPermission/main.mm)
target_link_libraries(HearloAudioPermission PRIVATE "-framework Foundation" "-framework CoreAudio")
target_compile_options(HearloAudioPermission PRIVATE -fobjc-arc -Wall -Wextra -Werror)

add_executable(audio-permission-tests ../Tests/AudioPermissionTests.mm)
target_link_libraries(audio-permission-tests PRIVATE "-framework Foundation" "-framework CoreAudio")
target_compile_options(audio-permission-tests PRIVATE -fobjc-arc -Wall -Wextra -Werror)
add_test(NAME audio-permission COMMAND audio-permission-tests)
add_test(NAME audio-permission-owner COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/Tests/AudioPermissionOwnerTests.py" "$<TARGET_FILE:audio-permission-tests>")
set_tests_properties(audio-permission-owner PROPERTIES TIMEOUT 20)

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/system-audio-permission-tests"
    COMMAND "${HEARLO_XCRUN}" swiftc -swift-version 6 -O -parse-as-library
        "${CMAKE_CURRENT_SOURCE_DIR}/SystemAudioPermission.swift" "${CMAKE_SOURCE_DIR}/Tests/SystemAudioPermissionTests.swift"
        -o "${CMAKE_CURRENT_BINARY_DIR}/system-audio-permission-tests"
    DEPENDS SystemAudioPermission.swift "${CMAKE_SOURCE_DIR}/Tests/SystemAudioPermissionTests.swift" VERBATIM)
add_custom_target(system-audio-permission-test-tool ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/system-audio-permission-tests")
add_test(NAME system-audio-permission COMMAND "${CMAKE_CURRENT_BINARY_DIR}/system-audio-permission-tests")
set_tests_properties(system-audio-permission PROPERTIES TIMEOUT 45)
add_custom_command(OUTPUT "${HEARLO_APP}/Contents/MacOS/Hearlo"
    COMMAND "${HEARLO_XCRUN}" swiftc -swift-version 6 -O -parse-as-library
        -sdk "${HEARLO_MACOS_SDK}" -target arm64-apple-macos14.0
        -import-objc-header "${CMAKE_SOURCE_DIR}/Bridge/BridgeProtocol.h"
        ${app_sources} "$<TARGET_FILE:HearloBridgeProtocol>"
        -lc++ -framework SwiftUI -framework AppKit -framework Foundation -framework ServiceManagement -framework Security
        -o "${HEARLO_APP}/Contents/MacOS/Hearlo"
    COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_FILE:HearloBridge>" "${HEARLO_APP}/Contents/MacOS/HearloBridge"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "$<TARGET_BUNDLE_DIR:HearloAudioProbe>"
        "${HEARLO_APP}/Contents/Helpers/HearloAudioProbe.app"
    COMMAND "${CMAKE_COMMAND}" -E copy "$<TARGET_FILE:HearloAudioPermission>"
        "${HEARLO_APP}/Contents/Helpers/HearloAudioPermission"
    DEPENDS ${app_sources} "${CMAKE_SOURCE_DIR}/Bridge/BridgeProtocol.h"
        HearloBridgeProtocol HearloBridge HearloAudioProbe HearloAudioPermission
    VERBATIM)
add_custom_target(HearloApp ALL DEPENDS "${HEARLO_APP}/Contents/MacOS/Hearlo")

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/route-settings-tests"
    COMMAND "${HEARLO_XCRUN}" swiftc -swift-version 6 -O -parse-as-library
        "${CMAKE_CURRENT_SOURCE_DIR}/RouteSettings.swift" "${CMAKE_SOURCE_DIR}/Tests/RouteSettingsTests.swift"
        -o "${CMAKE_CURRENT_BINARY_DIR}/route-settings-tests"
    DEPENDS RouteSettings.swift "${CMAKE_SOURCE_DIR}/Tests/RouteSettingsTests.swift" VERBATIM)
add_custom_target(route-settings-test-tool ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/route-settings-tests")
add_test(NAME route-settings COMMAND "${CMAKE_CURRENT_BINARY_DIR}/route-settings-tests")

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/app-model-tests"
    COMMAND "${HEARLO_XCRUN}" swiftc -swift-version 6 -O -parse-as-library
        -sdk "${HEARLO_MACOS_SDK}" -target arm64-apple-macos14.0
        "${CMAKE_CURRENT_SOURCE_DIR}/AppModel.swift" "${CMAKE_CURRENT_SOURCE_DIR}/RouteSettings.swift"
        "${CMAKE_CURRENT_SOURCE_DIR}/Diagnostics.swift"
        "${CMAKE_CURRENT_SOURCE_DIR}/LoginItem.swift"
        "${CMAKE_CURRENT_SOURCE_DIR}/EffectSampleExport.swift"
        "${CMAKE_SOURCE_DIR}/Tests/AppModelTests.swift" -framework AppKit -framework ServiceManagement
        -o "${CMAKE_CURRENT_BINARY_DIR}/app-model-tests"
    DEPENDS AppModel.swift RouteSettings.swift Diagnostics.swift LoginItem.swift EffectSampleExport.swift "${CMAKE_SOURCE_DIR}/Tests/AppModelTests.swift" VERBATIM)
add_custom_target(app-model-test-tool ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/app-model-tests")
add_test(NAME app-model COMMAND "${CMAKE_CURRENT_BINARY_DIR}/app-model-tests")
add_test(NAME app-build-script COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/Tests/BuildAppScriptTests.py")

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/login-item-tests"
    COMMAND "${HEARLO_XCRUN}" swiftc -swift-version 6 -O -parse-as-library
        -sdk "${HEARLO_MACOS_SDK}" -target arm64-apple-macos14.0
        "${CMAKE_CURRENT_SOURCE_DIR}/LoginItem.swift" "${CMAKE_SOURCE_DIR}/Tests/LoginItemTests.swift"
        -framework ServiceManagement -o "${CMAKE_CURRENT_BINARY_DIR}/login-item-tests"
    DEPENDS LoginItem.swift "${CMAKE_SOURCE_DIR}/Tests/LoginItemTests.swift" VERBATIM)
add_custom_target(login-item-test-tool ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/login-item-tests")
add_test(NAME login-item COMMAND "${CMAKE_CURRENT_BINARY_DIR}/login-item-tests")

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/diagnostic-export-tests"
    COMMAND "${HEARLO_XCRUN}" swiftc -swift-version 6 -O -parse-as-library
        "${CMAKE_CURRENT_SOURCE_DIR}/Diagnostics.swift" "${CMAKE_SOURCE_DIR}/Tests/DiagnosticsTests.swift"
        -o "${CMAKE_CURRENT_BINARY_DIR}/diagnostic-export-tests"
    DEPENDS Diagnostics.swift "${CMAKE_SOURCE_DIR}/Tests/DiagnosticsTests.swift" VERBATIM)
add_custom_target(diagnostic-export-test-tool ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/diagnostic-export-tests")
add_test(NAME diagnostic-export COMMAND "${CMAKE_CURRENT_BINARY_DIR}/diagnostic-export-tests")

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/effect-sample-export-tests"
    COMMAND "${HEARLO_XCRUN}" swiftc -swift-version 6 -O -parse-as-library
        "${CMAKE_CURRENT_SOURCE_DIR}/EffectSampleExport.swift" "${CMAKE_SOURCE_DIR}/Tests/EffectSampleExportTests.swift"
        -o "${CMAKE_CURRENT_BINARY_DIR}/effect-sample-export-tests"
    DEPENDS EffectSampleExport.swift "${CMAKE_SOURCE_DIR}/Tests/EffectSampleExportTests.swift" VERBATIM)
add_custom_target(effect-sample-export-test-tool ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/effect-sample-export-tests")
add_test(NAME effect-sample-export COMMAND "${CMAKE_CURRENT_BINARY_DIR}/effect-sample-export-tests")

add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/bridge-xpc-client"
    COMMAND "${HEARLO_XCRUN}" swiftc -swift-version 6 -O -parse-as-library
        -import-objc-header "${CMAKE_SOURCE_DIR}/Tests/BridgeXPCSupport.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/BridgeClient.swift" "${CMAKE_SOURCE_DIR}/Tests/BridgeXPCClient.swift"
        "$<TARGET_FILE:HearloBridgeTestSupport>" "$<TARGET_FILE:HearloBridgeProtocol>" -lc++ -framework Foundation -framework Security
        -o "${CMAKE_CURRENT_BINARY_DIR}/bridge-xpc-client"
    DEPENDS BridgeClient.swift "${CMAKE_SOURCE_DIR}/Tests/BridgeXPCClient.swift" "${CMAKE_SOURCE_DIR}/Tests/BridgeXPCSupport.h"
        HearloBridgeTestSupport HearloBridgeProtocol VERBATIM)
add_custom_target(bridge-xpc-client-tool ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/bridge-xpc-client")
