cmake_minimum_required(VERSION 3.18)
project(blocksize_tuner LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

# RTX 3050 Laptop = compute capability 8.6. Override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

add_executable(sweep src/main.cu src/kernels.cu)
target_compile_options(sweep PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>)
