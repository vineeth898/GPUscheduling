#pragma once
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t err__ = (call);                                                 \
    if (err__ != cudaSuccess) {                                                 \
      std::fprintf(stderr, "CUDA error '%s' at %s:%d\n",                        \
                   cudaGetErrorString(err__), __FILE__, __LINE__);              \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)
