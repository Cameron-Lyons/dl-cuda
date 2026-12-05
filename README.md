# dl-cuda

dl-cuda is a GPU-accelerated deep learning framework in CUDA C++.

## Architecture

This repository exposes a single API:

- `Tensor` with typed shapes and dtypes (`float32`, `float16`, `bfloat16`, `int32`) instead of raw
  pointer I/O
- Mixed-precision CUDA paths for tensor ops, modules, losses, and optimizer updates
- Optimizers for SGD, momentum SGD, Adam, AdamW, and RMSProp with parameter groups,
  weight decay, learning-rate schedulers, and optimizer-state checkpoints
- Basic tensor ops: broadcast elementwise add, subtract, multiply, and divide; 2D matmul; sum
  reduction; and storage-sharing reshape views
- `AutoTensor` and `GradientTape` autograd for tensor-op graphs, custom registered ops, and manual
  `Module::Forward` and `Module::Backward` implementations wrapped as tape nodes
- `RuntimeContext` for cuBLAS, TF32, seed, and stream control with no global runtime state
- `Module` and `Sequential` with explicit `std::unique_ptr` ownership and stable parameter caches
- Explicit `Status` and `Result<T>` error propagation with no `exit(...)` fast-fail path
- Named state-dict checkpoints with metadata and strict validation
- Public core API under `include/dl_cuda/*`
- Example workflows separated from the core target and header aggregate
- Single CLI with declarative option and config parsing (`train-xor`, `train-char`, `sample-char`)

## Build

```sh
cmake -S . -B build
cmake --build build -j
```

If your GPU architecture is not detected by default, set it explicitly:

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89
```

To run host-side tests and parser checks on a machine without `nvcc`, disable CUDA:

```sh
cmake -S . -B build-host -DDL_CUDA_ENABLE_CUDA=OFF
cmake --build build-host -j
ctest --test-dir build-host --output-on-failure
```

## CLI

```sh
./build/dl-cuda train-xor --epochs 3000 --lr 0.1
./build/dl-cuda train-char --epochs 800 --print-every 50
./build/dl-cuda train-char --data data/corpus.txt --epochs 800
./build/dl-cuda train-char --data data/corpus.txt --val-fraction 0.1 --test-fraction 0.1
./build/dl-cuda sample-char --checkpoint char.ckpt --gen-len 200
./build/dl-cuda sample-char --checkpoint char.best.ckpt --prompt "To be" --gen-len 200
./build/dl-cuda sample-char --checkpoint char.ckpt --data data/corpus.txt --gen-len 200
```

Pass options as `--name value` or `--name=value`.

`train-char` and `sample-char` default to the embedded demo corpus. Pass `--data PATH` to train or
sample with a text file. Use the same corpus when sampling a custom checkpoint. Checkpoints record
corpus and vocabulary fingerprints, and `sample-char` validates them before generating.

`train-char` splits eligible corpus windows into train, validation, and test ranges with
`--val-fraction` and `--test-fraction`. It records metric history in checkpoint metadata and
evaluates validation every `--val-every` epochs. It saves the validation-selected model to
`--best-checkpoint`, which defaults to a path derived from `--checkpoint` such as `char.best.ckpt`.
Pass `--early-stop-patience` to stop early. After training, `train-char` reports test metrics on the
selected model. `sample-char` accepts `--prompt`, and the programmatic `SampleChar` API accepts
`SampleCharConfig::prompt`.

Pass a `key=value` config file to any subcommand:

```sh
./build/dl-cuda train-char --config configs/char_train.cfg
```

Config keys match CLI option names without the leading `--`:

```ini
seq-len=64
data=data/corpus.txt
print-every=50
val-fraction=0.1
test-fraction=0.1
best-checkpoint=char.best.ckpt
prompt=To be
use-cublas=false
tf32=false
save=false
```

## Programmatic API

Core library:

```cpp
#include "dl_cuda.hpp"

int main() {
  dlcuda::Status status = dlcuda::Status::Ok();
  return status.ok() ? 0 : 1;
}
```

Example workflows:

```cpp
#include "dl_cuda_examples.hpp"

int main() {
  dlcuda::TrainXorConfig cfg;
  cfg.epochs = 1000;
  dlcuda::Status status = dlcuda::TrainXor(cfg);
  return status.ok() ? 0 : 1;
}
```

## Checkpoints

Checkpoints store:

- format and version metadata
- model name
- named tensors with name, dtype, shape, and raw bytes
- epoch and step progress
- training config, scheduler state, RNG state, metric history, split metadata, and extra metadata
- corpus and vocabulary metadata for `train-char` runs
- embedded optimizer state when saved through the optimizer-aware overload

`LoadCheckpoint(...)` validates the model name and tensor schema before loading. Optimizer-aware
loads also require optimizer state so `--resume` does not silently continue from weights only.

Optimizers expose `SaveCheckpoint(...)` and `LoadCheckpoint(...)` for stateful resume. Optimizer
checkpoints store the optimizer type, hyperparameters, step count, parameter groups, and
per-parameter optimizer state tensors.

## Tests

- `host_tests`: host-only checks for `Status`, `Result`, and `CharVocab`
- `cli_tests`: host-only checks for the shared CLI and config parser
- `gpu_correctness_tests`: GPU checks for tensor ops, mixed precision, layers, losses, optimizers,
  checkpoints, and autograd
- `char_lm_smoke`: GPU CLI smoke test for `dl-cuda train-char` training, evaluation, and generation

For a warnings-as-errors build without `nvcc`, run:

```sh
./scripts/check_no_warnings_build.sh build-warnings host
```

## License

MIT
