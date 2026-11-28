add_library(HearloBridgeProtocol STATIC BridgeProtocol.mm)
target_include_directories(HearloBridgeProtocol PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(HearloBridgeProtocol PUBLIC "-framework Foundation" "-framework Security")
target_compile_options(HearloBridgeProtocol PRIVATE -fobjc-arc -Wall -Wextra -Werror)

add_library(HearloBridgeController STATIC BridgeController.mm BridgeListener.mm)
target_link_libraries(HearloBridgeController PUBLIC HearloBridgeProtocol)
target_compile_options(HearloBridgeController PRIVATE -fobjc-arc -Wall -Wextra -Werror)
if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10")
    target_compile_definitions(HearloBridgeController PRIVATE HEARLO_RAW10_MODEL=1)
elseif(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "mfa-linear")
    target_compile_definitions(HearloBridgeController PRIVATE HEARLO_MFA_LINEAR_MODEL=1)
endif()

if(HEARLO_QWEN_MODEL_DIR)
    target_compile_definitions(HearloBridgeController PRIVATE HEARLO_QWEN_METAL=1)
endif()

add_executable(HearloBridge main.mm)
target_link_libraries(HearloBridge PRIVATE HearloBridgeController)
target_compile_options(HearloBridge PRIVATE -fobjc-arc -Wall -Wextra -Werror)

add_executable(bridge-controller-probe ../Tests/BridgeControllerProbe.mm)
target_link_libraries(bridge-controller-probe PRIVATE HearloBridgeController)
target_compile_options(bridge-controller-probe PRIVATE -fobjc-arc -Wall -Wextra -Werror)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME audio-source-standby COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/Tests/SourceStandbyTests.py" "$<TARGET_FILE:process-details-tests>")
set_tests_properties(audio-source-standby PROPERTIES TIMEOUT 15)
if(HEARLO_ACOUSTIC_MODEL_KIND STREQUAL "raw10")
    add_executable(raw10-bridge-config-probe ../Tests/Raw10BridgeConfigProbe.mm)
    target_link_libraries(raw10-bridge-config-probe PRIVATE HearloBridgeController)
    target_compile_options(raw10-bridge-config-probe PRIVATE -fobjc-arc -Wall -Wextra -Werror)
    add_test(NAME raw10-bridge-config COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/Tests/Raw10BridgeConfigTests.py" "$<TARGET_FILE:raw10-bridge-config-probe>")
    set_tests_properties(raw10-bridge-config PROPERTIES TIMEOUT 20)
endif()
add_test(NAME bridge-controller COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/Tests/BridgeControllerTests.py" "$<TARGET_FILE:bridge-controller-probe>")
set_tests_properties(bridge-controller PROPERTIES TIMEOUT 45)
add_test(NAME bridge-source-idle COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/Tests/BridgeControllerTests.py" "$<TARGET_FILE:bridge-controller-probe>"
    source_idle_resume source_idle_start source_idle_stop source_idle_recovery source_idle_recovery_stop source_idle_hang source_idle_stale source_idle_delayed source_exit_backlog source_playing_stall source_idle_chatter source_idle_layout)
set_tests_properties(bridge-source-idle PROPERTIES TIMEOUT 40)
add_test(NAME controller-lease COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/Tests/BridgeControllerTests.py" "$<TARGET_FILE:bridge-controller-probe>"
    controller_lease controller_lease_failure)
set_tests_properties(controller-lease PROPERTIES TIMEOUT 35)
add_test(NAME bridge-output-switch COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/Tests/BridgeOutputSwitchTests.py" "$<TARGET_FILE:bridge-controller-probe>")
set_tests_properties(bridge-output-switch PROPERTIES TIMEOUT 90)
add_test(NAME bridge-output-fallback COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/Tests/BridgeOutputFallbackTests.py" "$<TARGET_FILE:bridge-controller-probe>")
set_tests_properties(bridge-output-fallback PROPERTIES TIMEOUT 90)
add_executable(bridge-restore-probe ../Tests/BridgeRestoreProbe.mm)
target_link_libraries(bridge-restore-probe PRIVATE HearloBridgeController)
target_compile_options(bridge-restore-probe PRIVATE -fobjc-arc -Wall -Wextra -Werror)
add_test(NAME bridge-restore COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_SOURCE_DIR}/Tests/BridgeRestoreTests.py" "$<TARGET_FILE:bridge-restore-probe>")
set_tests_properties(bridge-restore PROPERTIES TIMEOUT 60)

add_executable(bridge-xpc-service ../Tests/BridgeXPCService.mm)
add_library(HearloBridgeTestSupport STATIC ../Tests/BridgeXPCSupport.mm)
target_link_libraries(HearloBridgeTestSupport PUBLIC HearloBridgeProtocol)
target_compile_options(HearloBridgeTestSupport PRIVATE -fobjc-arc -Wall -Wextra -Werror)
target_link_libraries(bridge-xpc-service PRIVATE HearloBridgeController HearloBridgeTestSupport)
target_compile_options(bridge-xpc-service PRIVATE -fobjc-arc -Wall -Wextra -Werror)

if(HEARLO_QWEN_MODEL_DIR)
    add_test(NAME bridge-model-switch COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_SOURCE_DIR}/Tests/BridgeControllerTests.py" "$<TARGET_FILE:bridge-controller-probe>" model_switch)
    set_tests_properties(bridge-model-switch PROPERTIES TIMEOUT 20)
endif()
