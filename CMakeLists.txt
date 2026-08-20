cmake_minimum_required(VERSION 3.15)

project(DupDetect)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenSSL REQUIRED)

add_executable(DupDetect
    src/main.cpp
    src/scanner.cpp
    src/detector.cpp
    src/hasher.cpp
    src/reporter.cpp
)

target_link_libraries(DupDetect PRIVATE OpenSSL::Crypto)

target_include_directories(DupDetect PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)