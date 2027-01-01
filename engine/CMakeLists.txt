cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Default Turing+ (75..120). On CUDA < 13.0, also include Pascal (61) for GTX 10-series.
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;100;120" CACHE STRING "CUDA target architectures")
    set(_ANIRES_AUTO_ARCHS ON)
endif()

project(anires_engine LANGUAGES CXX CUDA)

if(_ANIRES_AUTO_ARCHS AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
    set(CMAKE_CUDA_ARCHITECTURES "61;75;80;86;89;100;120" CACHE STRING "CUDA target architectures" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(ANIRES_PORTABLE_CPU "Build portable x86-64 binary without -march=native" OFF)

string(REPLACE ";" "," ANIRES_ARCH_LIST "${CMAKE_CUDA_ARCHITECTURES}")

find_package(CUDAToolkit REQUIRED)
if(WIN32 AND DEFINED ENV{FFMPEG_ROOT})
    set(FFMPEG_ROOT "$ENV{FFMPEG_ROOT}")
    add_library(anires_ffmpeg INTERFACE)
    target_include_directories(anires_ffmpeg INTERFACE "${FFMPEG_ROOT}/include")
    target_link_directories(anires_ffmpeg INTERFACE "${FFMPEG_ROOT}/lib")
    target_link_libraries(anires_ffmpeg INTERFACE avformat avcodec avutil swscale)
    set(ANIRES_FFMPEG_TARGET anires_ffmpeg)
else()
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswscale)
        set(ANIRES_FFMPEG_TARGET PkgConfig::FFMPEG)
    else()
        message(FATAL_ERROR "FFmpeg not found. Install pkg-config + libav* dev packages, or set FFMPEG_ROOT on Windows.")
    endif()
endif()
find_package(Threads REQUIRED)

if(MSVC)
    set(ANIRES_CXX_FLAGS /O2 /W3 /EHsc)
    set(ANIRES_HOST_FLAG "/O2,/EHsc")
    set(ANIRES_TEST_FLAGS /O2 /EHsc)
else()
    if(ANIRES_PORTABLE_CPU)
        set(ANIRES_CPU_FLAG "")
    else()
        set(ANIRES_CPU_FLAG "-march=native")
    endif()
    set(ANIRES_CXX_FLAGS -O3 -Wall -Wextra -Wno-unused-parameter ${ANIRES_CPU_FLAG})
    set(ANIRES_HOST_FLAG -O3)
    set(ANIRES_TEST_FLAGS -O3)
endif()

add_library(anires_core STATIC
    src/autotune.cpp
    src/gpu_arch.cpp
    src/model_loader.cpp
    src/native_backend.cpp
    src/video_pipeline.cpp
    src/server.cpp
    src/kernels/fused_stem_head.cu
    src/kernels/fused_block.cu
    src/kernels/frame_cache.cu
    src/kernels/v2_kernels.cu
)

target_compile_definitions(anires_core PUBLIC
    ANIRES_COMPILED_CUDA_ARCHS="${ANIRES_ARCH_LIST}"
)

target_include_directories(anires_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_compile_options(anires_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ANIRES_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=${ANIRES_HOST_FLAG}>
)

target_link_libraries(anires_core PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    ${ANIRES_FFMPEG_TARGET}
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

if(WIN32)
    target_link_libraries(anires_core PUBLIC ws2_32)
endif()

add_executable(anires src/main.cpp)
target_link_libraries(anires PRIVATE anires_core)
target_compile_options(anires PRIVATE ${ANIRES_CXX_FLAGS})

add_executable(test_anires_engine tests/test_engine.cpp)
target_link_libraries(test_anires_engine PRIVATE anires_core)
target_compile_options(test_anires_engine PRIVATE ${ANIRES_TEST_FLAGS})
