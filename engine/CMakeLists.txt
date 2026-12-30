cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Turing (75), Ampere (80, 86), Ada Lovelace (89), Blackwell (100, 120) + PTX forward compat
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;100;120" CACHE STRING "CUDA target architectures")
endif()

project(anires_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(ANIRES_PORTABLE_CPU "Build portable x86-64 binary without -march=native" OFF)

string(REPLACE ";" "," ANIRES_ARCH_LIST "${CMAKE_CUDA_ARCHITECTURES}")

find_package(CUDAToolkit REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswscale)
find_package(Threads REQUIRED)

if(ANIRES_PORTABLE_CPU)
    set(ANIRES_CPU_FLAG "")
else()
    set(ANIRES_CPU_FLAG "-march=native")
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
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter ${ANIRES_CPU_FLAG}>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math --expt-relaxed-constexpr -Xcompiler=-O3>
)

target_link_libraries(anires_core PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    PkgConfig::FFMPEG
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

add_executable(anires src/main.cpp)
target_link_libraries(anires PRIVATE anires_core)
target_compile_options(anires PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter ${ANIRES_CPU_FLAG})

add_executable(test_anires_engine tests/test_engine.cpp)
target_link_libraries(test_anires_engine PRIVATE anires_core)
target_compile_options(test_anires_engine PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
