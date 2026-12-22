# Turing (sm_75)

The `sm75` branch builds Basalt-Ada for a Turing GPU of compute capability 7.5 (RTX 20-series, such as the RTX 2080 Ti).
A build is for one compute capability, so a 7.5 build runs on Turing only and an 8.9 build is unchanged.

The first target is Qwen4-35B-A3B with its MTP draft. DFlash 2 and image input are not covered yet.

## Building

Linux needs CUDA 13 (13.x still targets sm_75), GCC 13+, CMake 3.24+ and Ninja.

```sh
export CUDACXX=/usr/local/cuda/bin/nvcc
cmake -S . -B build75 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build build75
```

## Checking a card

Run the instruction test first, then the GPU parity tests:

```sh
./build75/turing_ptx_test
ctest --test-dir build75 -L gpu --output-on-failure
```

`turing_ptx_test` runs each sm_75 replacement below against a CPU reference and must print `all passed`. The parity
tests compare the real kernels with their CPU references.

`tools/check_turing.sh` runs all of it on the card and keeps one log, `turing-check-DATE/check.log`, with the files
each step wrote beside it:

```sh
tools/check_turing.sh models/Qwen4-35B-A3B-NVFP4.basalt
```

1. The system: the commit, the card, its PCIe link, the driver, CUDA, RAM and the model file.
2. The build into `build75` (`SKIP_BUILD=1` uses it as built).
3. `turing_ptx_test`, then `ctest -L gpu`. A failed instruction test stops the run.
4. `basalt doctor` on the model.
5. The memory plan: the engine's dry run of the start (`--gpu-plan` with the model) at 8192 to 131072 cells, with int8
   KV and the MTP drafter. Each line shows what goes on the card and how many experts the cache keeps. The run takes the
   largest context whose cache keeps 90% of the experts it keeps at 8192 (`MAX_CONTEXT=N` sets it instead).
6. A Qwen4 launch on a chat prompt with drafting off and on. Greedy output must be the same tokens both times.
7. `basalt-bench`: the three decode fixtures and a 16384-token prompt (`PREFILL=N`), with the card's VRAM, power,
   clocks and temperature sampled every second beside it.

The summary lists each step as ok or failed and the `basalt serve` line with the chosen settings.

## How the kernels run on sm_75

Turing lacks several instructions the Ada kernels use. `include/basalt/kernels/turing_ptx.cuh` defines
`BASALT_TURING_PTX(ptx, turing)`: an asm statement compiles `ptx` on sm_80 and newer and `turing` on sm_75.

| sm_80 / sm_89 | sm_75 |
| --- | --- |
| `cp.async` (4, 8, 16 bytes, src-size) | a synchronous load and shared-memory store; commit and wait do nothing |
| `mma` m16n8k16 / m16n8k32 int8 | two / four `mma` m8n8k16 |
| `mma` m16n8k16 f16 | two `mma` m16n8k8 |
| `mma` bf16, tf32 | operands rounded to f16, clamped to +-65504, then f16 `mma` m16n8k8 |
| `mma` m16n8k32 e4m3, `cvt` from e4m3 | e4m3 widened to f16 exactly with integer ops, then f16 `mma` m16n8k8 |
| `cvt.rn.bf16x2.f32`, `cvt.rna.tf32.f32`, `max.f16x2` | integer and compare sequences, same results |
| `__reduce_*_sync`, `mbarrier` (GDN prompt) | shuffles; a shared-memory counter |

A block may opt into 64 KB of shared memory on Turing (`basalt::core::kSmemOptIn`). Kernels pick fewer pipeline stages
or smaller tiles where that is less than they ask for, and the hyper-connection read takes its encoded route at every
window width.

## Known limits

- bf16 and tf32 operands lose range on sm_75: a value past +-65504 is clamped. Model activations rarely reach it, but
  the quality suite has not been run on Turing.
- The v2 fused prompt kernels for IQ-quantized experts need more than 64 KB; the native kernels run in their place.
- Speed is untuned: the synchronous copies give up the copy and compute overlap that `cp.async` gave.
- The prompt's BF16 projections run through cuBLAS. A card it runs no BF16 product on stops at start with that
  message rather than at the first prompt.
