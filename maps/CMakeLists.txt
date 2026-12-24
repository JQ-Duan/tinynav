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

add_executable(tinynav_map_check map_check.cpp)
target_link_libraries(tinynav_map_check PRIVATE tinynav_maps)

if(BUILD_TESTING)
    add_executable(map_store_test ../tests/map_store_test.cpp)
    target_link_libraries(map_store_test PRIVATE tinynav_maps SQLite::SQLite3)
    add_test(NAME map_store COMMAND map_store_test)
endif()
