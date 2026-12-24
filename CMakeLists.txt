cmake_minimum_required(VERSION 3.16)
project(tinynav_cpp LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d)
find_package(Threads REQUIRED)

add_library(tinynav_sensor_receiver frontend/sensors/sensor_receiver.cpp)
target_include_directories(tinynav_sensor_receiver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(tinynav_sensor_receiver PUBLIC cxx_std_17)
set_target_properties(tinynav_sensor_receiver PROPERTIES CXX_EXTENSIONS OFF)
ament_target_dependencies(tinynav_sensor_receiver rclcpp rcl_interfaces sensor_msgs)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tinynav_sensor_receiver PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(tinynav_sensor_processing
    frontend/sensors/imu_buffer.cpp
    frontend/sensors/frame_assembler.cpp
    frontend/sensors/data_preparer.cpp)
target_include_directories(tinynav_sensor_processing PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS})
target_compile_features(tinynav_sensor_processing PUBLIC cxx_std_17)
set_target_properties(tinynav_sensor_processing PROPERTIES CXX_EXTENSIONS OFF)
ament_target_dependencies(tinynav_sensor_processing sensor_msgs)
target_link_libraries(tinynav_sensor_processing ${OpenCV_LIBS} Threads::Threads)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tinynav_sensor_processing PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(tinynav_inference infrastructure/inference/inference_session.cpp)
target_include_directories(tinynav_inference PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(tinynav_inference PUBLIC cxx_std_17)
set_target_properties(tinynav_inference PROPERTIES CXX_EXTENSIONS OFF)

add_library(tinynav_visual_frontend
    frontend/features/feature_types.cpp
    frontend/features/feature_extractor.cpp
    frontend/features/feature_matcher.cpp
    frontend/features/geometry_checker.cpp
    frontend/features/visual_frontend.cpp)
target_link_libraries(tinynav_visual_frontend PUBLIC
    tinynav_sensor_processing tinynav_inference)
set_target_properties(tinynav_visual_frontend PROPERTIES CXX_EXTENSIONS OFF)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tinynav_inference PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(tinynav_visual_frontend PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(TINYNAV_ENABLE_VIO "Build the GTSAM visual-inertial window optimizer" OFF)
if(TINYNAV_ENABLE_VIO)
    find_package(GTSAM 4.2 REQUIRED)
    find_package(GTSAM_UNSTABLE REQUIRED)
    add_library(tinynav_vio
        frontend/vio/initializer.cpp
        frontend/vio/imu_preintegrator.cpp
        frontend/vio/track_manager.cpp
        frontend/vio/sliding_window.cpp
        frontend/vio/window_optimizer.cpp
        frontend/vio/keyframe_selector.cpp
        frontend/vio/vio_estimator.cpp)
    target_link_libraries(tinynav_vio PUBLIC tinynav_visual_frontend gtsam gtsam_unstable)
    set_target_properties(tinynav_vio PROPERTIES CXX_EXTENSIONS OFF)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(tinynav_vio PRIVATE -Wall -Wextra -Wpedantic)
    endif()
else()
    message(STATUS "GTSAM VIO disabled; enable TINYNAV_ENABLE_VIO to build the VIO modules")
endif()

option(TINYNAV_ENABLE_TENSORRT "Build GPU inference for visual features, stereo and retrieval" OFF)
if(TINYNAV_ENABLE_TENSORRT)
    if(CMAKE_VERSION VERSION_LESS 3.17)
        message(FATAL_ERROR "TensorRT support requires CMake 3.17+ for FindCUDAToolkit")
    endif()
    find_package(CUDAToolkit REQUIRED)
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h
        HINTS ${TENSORRT_ROOT} ENV TENSORRT_ROOT
        PATH_SUFFIXES include include/aarch64-linux-gnu include/x86_64-linux-gnu)
    find_library(TENSORRT_LIBRARY nvinfer
        HINTS ${TENSORRT_ROOT} ENV TENSORRT_ROOT
        PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu lib/x86_64-linux-gnu)
    if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
        message(FATAL_ERROR "TensorRT headers/library missing; set TENSORRT_ROOT to the installed SDK")
    endif()
    add_library(tinynav_tensorrt infrastructure/inference/tensorrt_session.cpp)
    target_include_directories(tinynav_tensorrt PRIVATE ${TENSORRT_INCLUDE_DIR})
    target_link_libraries(tinynav_tensorrt PUBLIC tinynav_inference
        PRIVATE ${TENSORRT_LIBRARY} CUDA::cudart)
    set_target_properties(tinynav_tensorrt PROPERTIES CXX_EXTENSIONS OFF)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(tinynav_tensorrt PRIVATE -Wall -Wextra -Wpedantic)
    endif()
else()
    message(STATUS "TensorRT inference disabled; build includes adapters and geometry for CPU tests")
endif()

add_executable(tinynav main.cpp)
target_link_libraries(tinynav PRIVATE tinynav_sensor_receiver)
set_target_properties(tinynav PROPERTIES CXX_EXTENSIONS OFF)

include(CTest)
if(BUILD_TESTING)
    add_executable(sensor_receiver_test tests/sensor_receiver_test.cpp)
    target_link_libraries(sensor_receiver_test PRIVATE tinynav_sensor_receiver)
    set_target_properties(sensor_receiver_test PROPERTIES CXX_EXTENSIONS OFF)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(sensor_receiver_test PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME sensor_receiver COMMAND sensor_receiver_test)
    set_tests_properties(sensor_receiver PROPERTIES
        TIMEOUT 30
        ENVIRONMENT "ROS_DOMAIN_ID=193;ROS_LOCALHOST_ONLY=1")

    add_executable(sensor_preparation_test tests/sensor_preparation_test.cpp)
    target_link_libraries(sensor_preparation_test PRIVATE tinynav_sensor_processing)
    set_target_properties(sensor_preparation_test PROPERTIES CXX_EXTENSIONS OFF)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(sensor_preparation_test PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME sensor_preparation COMMAND sensor_preparation_test)
    set_tests_properties(sensor_preparation PROPERTIES TIMEOUT 30)

    foreach(visual_test IN ITEMS feature_processing geometry_checker visual_frontend)
        add_executable(${visual_test}_test tests/${visual_test}_test.cpp)
        target_link_libraries(${visual_test}_test PRIVATE tinynav_visual_frontend)
        set_target_properties(${visual_test}_test PROPERTIES CXX_EXTENSIONS OFF)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${visual_test}_test PRIVATE -Wall -Wextra -Wpedantic)
        endif()
        add_test(NAME ${visual_test} COMMAND ${visual_test}_test)
        set_tests_properties(${visual_test} PROPERTIES TIMEOUT 30)
    endforeach()

    if(TINYNAV_ENABLE_VIO)
        foreach(vio_test IN ITEMS vio_imu vio_window vio_optimizer vio_estimator)
            add_executable(${vio_test}_test tests/${vio_test}_test.cpp)
            target_link_libraries(${vio_test}_test PRIVATE tinynav_vio)
            set_target_properties(${vio_test}_test PROPERTIES CXX_EXTENSIONS OFF)
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(${vio_test}_test PRIVATE -Wall -Wextra -Wpedantic)
            endif()
            add_test(NAME ${vio_test} COMMAND ${vio_test}_test)
            set_tests_properties(${vio_test} PROPERTIES TIMEOUT 60)
        endforeach()
    endif()

    if(TINYNAV_ENABLE_TENSORRT)
        find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc calib3d imgcodecs)
        add_executable(tensorrt_feature_smoke tests/tensorrt_feature_smoke.cpp)
        target_link_libraries(tensorrt_feature_smoke PRIVATE
            tinynav_visual_frontend tinynav_tensorrt ${OpenCV_LIBS})
        set_target_properties(tensorrt_feature_smoke PROPERTIES CXX_EXTENSIONS OFF)
        # Manual: requires compatible engine files and a textured input image.
        # It is intentionally not an unconditional CTest on CPU-only machines.
    endif()
endif()

add_library(tinynav_propagation frontend/imu/propagator.cpp)
target_link_libraries(tinynav_propagation PUBLIC tinynav_sensor_processing)
if(BUILD_TESTING)
    add_executable(propagator_test tests/propagator_test.cpp)
    target_link_libraries(propagator_test PRIVATE tinynav_propagation)
    add_test(NAME propagator COMMAND propagator_test)
endif()

add_subdirectory(maps)
add_subdirectory(semantics)
option(TINYNAV_ENABLE_ZED "Build the ZED SDK camera and SVO input" OFF)
add_subdirectory(zed)

if(TINYNAV_ENABLE_VIO)
    find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc features2d calib3d)
    add_library(tinynav_pipeline frontend/pipeline.cpp frontend/sensors/stereo.cpp)
    target_link_libraries(tinynav_pipeline PUBLIC tinynav_vio tinynav_propagation opencv_features2d)
    if(TINYNAV_ENABLE_TENSORRT)
        target_link_libraries(tinynav_pipeline PRIVATE tinynav_tensorrt)
        target_compile_definitions(tinynav_pipeline PRIVATE TINYNAV_TENSORRT)
    endif()
    if(BUILD_TESTING)
        add_executable(pipeline_test tests/pipeline_test.cpp)
        target_link_libraries(pipeline_test PRIVATE tinynav_pipeline)
        add_test(NAME pipeline COMMAND pipeline_test)
        add_executable(stereo_test tests/stereo_test.cpp)
        target_link_libraries(stereo_test PRIVATE tinynav_pipeline)
        add_test(NAME stereo COMMAND stereo_test)
    endif()

    add_subdirectory(mapping)
    add_subdirectory(backend)
    add_subdirectory(web)
    add_subdirectory(platforms)

    find_package(rosbag2_cpp REQUIRED)
    find_package(jsoncpp CONFIG REQUIRED)
    add_library(tinynav_runtime runtime/application.cpp runtime/session.cpp
        runtime/live.cpp runtime/replay.cpp runtime/color.cpp)
    ament_target_dependencies(tinynav_runtime rclcpp rosbag2_cpp)
    target_link_libraries(tinynav_runtime tinynav_pipeline tinynav_sensor_receiver
        tinynav_mapping tinynav_navigation tinynav_web tinynav_semantics JsonCpp::JsonCpp)
    if(TINYNAV_ENABLE_TENSORRT)
        target_link_libraries(tinynav_runtime tinynav_tensorrt)
        target_compile_definitions(tinynav_runtime PRIVATE TINYNAV_TENSORRT)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(tinynav_pipeline PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(tinynav_runtime PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    target_link_libraries(tinynav PRIVATE tinynav_runtime)
    target_compile_definitions(tinynav PRIVATE TINYNAV_RUNTIME)
    if(BUILD_TESTING)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME runtime_live COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_test.py" "$<TARGET_FILE:tinynav>")
        set_tests_properties(runtime_live PROPERTIES TIMEOUT 30
            ENVIRONMENT "ROS_DOMAIN_ID=192;ROS_LOCALHOST_ONLY=1")
        add_test(NAME replay_motion_rejected COMMAND tinynav replay --orb --bag unused --enable-motion)
        set_tests_properties(replay_motion_rejected PROPERTIES WILL_FAIL TRUE)
    endif()
endif()
