cmake_minimum_required(VERSION 3.20)
project(quiver VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(QUIVER_NATIVE "Tune for the build machine (-march=native); off = portable AVX2+FMA" ON)
option(QUIVER_PORTABLE_SCALAR "Disable SIMD kernels entirely (for old CPUs)" OFF)

if(MSVC)
  add_compile_options(/W4 /permissive- /EHsc)
  if(NOT QUIVER_PORTABLE_SCALAR)
    add_compile_options(/arch:AVX2)
  endif()
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
  if(QUIVER_PORTABLE_SCALAR)
  elseif(QUIVER_NATIVE)
    add_compile_options(-march=native)
  else()
    add_compile_options(-mavx2 -mfma)
  endif()
  if(MINGW)
    add_link_options(-static)  # self-contained binaries / DLL on Windows
  endif()
endif()

find_package(Threads REQUIRED)

add_library(quiver INTERFACE)
target_include_directories(quiver INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(quiver INTERFACE Threads::Threads)

add_library(quiver_c SHARED src/quiver_c.cpp)
target_link_libraries(quiver_c PRIVATE quiver)
set_target_properties(quiver_c PROPERTIES PREFIX "lib" CXX_VISIBILITY_PRESET hidden)

foreach(tool bench_churn bench_static)
  add_executable(${tool} tools/${tool}.cpp)
  target_link_libraries(${tool} PRIVATE quiver)
endforeach()

enable_testing()
add_executable(test_quiver tests/test_quiver.cpp)
target_link_libraries(test_quiver PRIVATE quiver)
add_test(NAME unit COMMAND test_quiver)
