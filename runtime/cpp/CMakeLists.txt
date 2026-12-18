cmake_minimum_required(VERSION 3.14)
project(superglue CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(Threads REQUIRED)

set(SUPERGLUE_TARGET_SUFFIX "c1200" CACHE STRING "Target suffix: a1000 or c1200")
if(SUPERGLUE_TARGET_SUFFIX STREQUAL "a1000" OR SUPERGLUE_TARGET_SUFFIX STREQUAL "c1200")
    set(SUPERGLUE_TARGET_NAME "superglue-${SUPERGLUE_TARGET_SUFFIX}")
else()
    message(FATAL_ERROR "SUPERGLUE_TARGET_SUFFIX must be a1000 or c1200")
endif()

set(BSNN_ROOT     "${CMAKE_SOURCE_DIR}/usr")
set(BSNN_INCLUDE  "${BSNN_ROOT}/include")
set(BSNN_LIB      "${BSNN_ROOT}/lib64/libbsnnrt.so")

add_executable(${SUPERGLUE_TARGET_NAME}
    src/main.cpp
    src/sg_npu.cpp
    src/sg_feature.cpp
    src/sg_match.cpp
    src/sg_draw.cpp
)

target_compile_options(${SUPERGLUE_TARGET_NAME} PRIVATE -O3)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|AARCH64|ARM64)$")
    target_compile_options(${SUPERGLUE_TARGET_NAME} PRIVATE -march=armv8.2-a+fp16)
endif()

target_include_directories(${SUPERGLUE_TARGET_NAME} PRIVATE
    ${BSNN_INCLUDE}
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(${SUPERGLUE_TARGET_NAME} PRIVATE
    ${BSNN_LIB}
    ${OpenCV_LIBS}
    Threads::Threads
)

set(_SDK_SYSROOT "${CMAKE_SYSROOT}")
if(NOT _SDK_SYSROOT AND DEFINED ENV{SDKTARGETSYSROOT})
    set(_SDK_SYSROOT "$ENV{SDKTARGETSYSROOT}")
endif()
if(_SDK_SYSROOT)
    foreach(_rpath_dir
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/atlas"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/blas"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/lapack"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/openblas-pthread"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/openblas-serial"
        "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu"
        "${_SDK_SYSROOT}/lib"
    )
        if(IS_DIRECTORY "${_rpath_dir}")
            target_link_options(${SUPERGLUE_TARGET_NAME} PRIVATE "-Wl,-rpath-link,${_rpath_dir}")
        endif()
    endforeach()
endif()

add_custom_command(TARGET ${SUPERGLUE_TARGET_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_SOURCE_DIR}/../prebuild"
    COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:${SUPERGLUE_TARGET_NAME}>"
            "${CMAKE_SOURCE_DIR}/../prebuild/"
)
