#pragma once

#include <cmath>

namespace dlcuda::detail {

// CUDA 13+ rejects CUB's built-in float max op in BlockReduce.
// Prefer this functor anywhere a float max reduction is needed.
struct FloatMaxReduce {
  __host__ __device__ __forceinline__ float operator()(float a, float b) const {
    return fmaxf(a, b);
  }
};

} // namespace dlcuda::detail
