cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(tinynav_maps LANGUAGES CXX)
    include(CTest)
    find_package(OpenCV 4 REQUIRED COMPONENTS core)
endif()

find_package(SQLite3 3.24 REQUIRED)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS schema.sql)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/schema.sql" TINYNAV_SQL)
configure_file(schema.hpp.in generated/map_schema.hpp @ONLY)

add_library(tinynav_maps map_store.cpp)
target_compile_features(tinynav_maps PUBLIC cxx_std_17)
target_include_directories(tinynav_maps PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/.." ${OpenCV_INCLUDE_DIRS}
                                       PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_link_libraries(tinynav_maps PUBLIC opencv_core PRIVATE SQLite::SQLite3)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tinynav_maps PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(tinynav_keyframes keyframe.cpp navigation_map.cpp)
target_link_libraries(tinynav_keyframes PUBLIC tinynav_maps)
if(TARGET tinynav_visual_frontend)
    target_link_libraries(tinynav_keyframes PUBLIC tinynav_visual_frontend)
else()
    target_sources(tinynav_keyframes PRIVATE ../frontend/features/feature_types.cpp)
endif()

add_executable(tinynav_map_check map_check.cpp)
target_link_libraries(tinynav_map_check PRIVATE tinynav_keyframes)

if(BUILD_TESTING)
    add_executable(map_store_test ../tests/map_store_test.cpp)
    target_link_libraries(map_store_test PRIVATE tinynav_keyframes SQLite::SQLite3)
    add_test(NAME map_store COMMAND map_store_test)

    add_executable(map_keyframe_test ../tests/map_keyframe_test.cpp)
    target_link_libraries(map_keyframe_test PRIVATE tinynav_keyframes)
    add_test(NAME map_keyframe COMMAND map_keyframe_test)

    option(TINYNAV_TEST_LEGACY_IMPORT "Test offline Python map conversion with NumPy" OFF)
    if(TINYNAV_TEST_LEGACY_IMPORT)
        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        add_test(NAME map_legacy_import COMMAND ${CMAKE_COMMAND} -E env
            "TINYNAV_MAP_CHECK=$<TARGET_FILE:tinynav_map_check>"
            "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/../tests/convert_legacy_map_test.py")
    endif()
endif()

add_library(tinynav_raycast raycast.cpp)
target_compile_features(tinynav_raycast PUBLIC cxx_std_17)
target_include_directories(tinynav_raycast PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/.." ${OpenCV_INCLUDE_DIRS})
target_link_libraries(tinynav_raycast PUBLIC opencv_core)
if(BUILD_TESTING)
    add_executable(raycast_test ../tests/raycast_test.cpp)
    target_link_libraries(raycast_test PRIVATE tinynav_raycast)
    add_test(NAME raycast COMMAND raycast_test)
endif()
