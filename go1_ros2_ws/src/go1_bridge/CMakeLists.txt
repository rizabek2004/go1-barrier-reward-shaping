cmake_minimum_required(VERSION 3.8)
project(go1_bridge)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
set(CMAKE_CXX_STANDARD 17)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(go1_msgs REQUIRED)
find_package(Boost REQUIRED)  # unitree_legged_sdk/loop.h includes boost/function.hpp

# unitree_legged_sdk v3.8.0 (Go1), vendored in <workspace>/third_party; override with -DUNITREE_SDK_DIR=...
set(UNITREE_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/unitree_legged_sdk" CACHE PATH "unitree_legged_sdk root")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
  set(UNITREE_ARCH arm64)
else()
  set(UNITREE_ARCH amd64)
endif()
set(UNITREE_SDK_LIB "${UNITREE_SDK_DIR}/lib/cpp/${UNITREE_ARCH}/libunitree_legged_sdk.a")
if(NOT EXISTS "${UNITREE_SDK_LIB}")
  message(FATAL_ERROR "unitree_legged_sdk not found at ${UNITREE_SDK_LIB}")
endif()

add_executable(go1_bridge_node src/go1_bridge_node.cpp)
target_include_directories(go1_bridge_node PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  "${UNITREE_SDK_DIR}/include"
  ${Boost_INCLUDE_DIRS})
target_link_libraries(go1_bridge_node "${UNITREE_SDK_LIB}" pthread)
ament_target_dependencies(go1_bridge_node rclcpp go1_msgs)

install(TARGETS go1_bridge_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

# the tests are not part of the published repository, so build them only where they exist
if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/test_safety_supervisor.cpp")
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_safety_supervisor test/test_safety_supervisor.cpp)
  target_include_directories(test_safety_supervisor PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()

ament_package()
