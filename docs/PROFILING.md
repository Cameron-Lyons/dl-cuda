# Profiling

`scripts/profile_char_lm.sh` profiles the `train-char` example with Nsight Systems.

## Prerequisites

- Compatible NVIDIA driver and CUDA toolkit runtime
- Nsight Systems (`nsys`) installed and on `PATH`

## Quick start

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./scripts/profile_char_lm.sh
```

The script writes an `.nsys-rep` report under `profiles/` and prints a CLI summary.

## Hotspot optimizations

- Computes categorical cross-entropy directly from logits instead of running softmax during
  training.
- Uses block-per-row kernels for softmax and logits cross-entropy row reductions.
- Pre-encodes the corpus once and fills training windows on device.
- Updates the generation context on device instead of copying the full context each step.
- Reuses tensors and runtime scratch buffers across training steps.
- Skips first-layer input-gradient work when callers only need parameter gradients.
- Uses cuBLAS for linear layers with TF32 enabled by default when supported.

## What to inspect first in Nsight

- Kernel launch counts for logits cross-entropy, optimizer, and linear layers.
- cuBLAS GEMM time compared with custom-kernel fallback time under `--no-cublas`.
- CUDA memcpy activity during generation and metric logging.
