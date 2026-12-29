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
3. `turing_ptx_test`, then `ctest -L gpu` (about 17 minutes; `SKIP_TESTS=1` leaves it out). A failed instruction test
   stops the run.
4. `basalt doctor` on the model.
5. The memory plan: the engine's dry run of the start (`--gpu-plan` with the model) at 8192 to 131072 cells, with int8
   KV and the MTP drafter. Each line shows what goes on the card and how many experts the cache keeps. The run takes the
   largest context whose cache keeps 90% of the experts it keeps at 8192 (`MAX_CONTEXT=N` sets it instead).
6. Four Qwen4 starts on a chat prompt (the pack needs `--spec` 2 or more): one as a server runs it (`--spec 8`), then
   three with the expert placement held (`--reproducible --adapt-every 0` and the first run's cache size): `--spec 8`
   twice and `--spec 2` once. The step prints the first run's reply as text and, for each pair, the first token where
   they part. The held runs must agree: a second run that differs means the card's sums do not repeat, and windows of
   2 and 8 that differ mean the window width changes them. The first run may part from them, because the GPU and the
   CPU round an expert differently and its adaptive tier moves experts between them. A split shows in the summary as
   `greedy check: SPLIT ...` and the bench still runs; only a start without tokens fails the step.
7. `basalt-bench`: the three decode fixtures and a 16384-token prompt (`PREFILL=N`), with the card's VRAM, power,
   clocks and temperature sampled every second beside it.

The summary lists each step as ok or failed and the `basalt serve` line with the chosen settings.

## Speed

`tools/turing_speed.sh MODEL.basalt` times the settings the speed work compares and ends with one summary
(about 40 minutes; `REPS`, `LONG_REPS` and `MAX_CONTEXT` change it, and `ONLY=hc` runs just that part, about 15).

- **oneshot:** a 96-token start, twice each way. `link` is the default: an adaptive round swaps at most what the probed
  link carries beside a window (8 on a 2.9 GB/s eGPU). `full` is 96 a round, the one-shot default before; a one-shot
  run waits for each round's copies, so on a slow link `full` loses most of its rate to them. `off` holds the cache.
- **short:** the server's replies cut at 96 tokens (`basalt-bench --max-reply 96`), the same three ways. The server
  already scaled its swaps to the link, so `link` and `off` should be close.
- **long:** the full fixtures, by default, with the swaps off and at `--max-context 32768`.
- **swaps:** the full fixtures at 4, 8, 16 and 24 swaps a round (8 is the default on a 2.9 GB/s link).
- **stages:** a server run with `--decode-timing` and one with `--profile` added. For each request the engine's log gives whom the
  verify waited on (`basalt decode split`): the GPU up to each layer's CPU experts, the CPU computing them (the GPU
  runs the layer's VRAM experts beside it, so this is the most it can cost), and the rest of the window. Then the GPU
  stages (`basalt decode GPU stages`) and the host's phases. The stamps between stages slow it, so its rates are not
  the ones above, and the first run's split is the one to read. A large CPU share means faster GPU kernels gain little.
- **hc:** the hyper-connection read at the 2048-wide shape (`hc_fp8_mix.cu`: E4M3 copies of its two matrices). First
  `build75/hc_fp8_mix_ref_parity --bench` (`BUILD_DIR`): the read's stream route (two kernels) against its encoded
  route (four) bit for bit at windows of 1 to 4 tokens, then us per read at 1 to 8 tokens on each route, and the
  router's GEMV and top-k alone, so the `hc-read1+router` stage splits into its parts. Then the engine four times, in
  the order `--exp hc_stream=0`, `4`, `2`, `0`: each with `--profile` for the two read stages' ms a window and once
  more for the fixtures' rates. `0` is the default, the encoded route at every width; `N` takes the stream route for
  windows of up to N tokens. The `--exp hc_read=1|2|3` switch picks among the BF16 reads, which this model's FP8 pack
  does not run.

## Prompts

`tools/turing_prompt.py MODEL.basalt` times how long the card reads Japanese prompts of about 100 to 3000 tokens, with one
server start a setting. Stop the running server first: it refuses to start while the card is in use.

An expert the card does not hold is either copied over the link or computed by the CPU. On a 2.9 GB/s eGPU one copy
takes about 0.6 ms, and the defaults were chosen for a faster link. On a 2080 Ti in such an enclosure with a Ryzen 7
8745HS, `--prefill-cpu-share 1 --short-read 256` took a 100-token prompt from 883 to 369 ms and a 250-token one from 1099
to 838 ms. From 500 tokens it changed nothing: most of the experts the card lacks then have more than 8 rows, and the
share gives the CPU only those with 8 or fewer.

`--exp prefill_cpu_rows=N` drops that limit. The CPU takes the experts with the fewest rows until it and the link would end
together, where one copy counts as N rows on the CPU. N is a constant, not a clock, so the same prompt is split the same way
each time. 0, the default, is the fixed share. On the same card and CPU, beside the two flags above, medians of 3 reads in ms:

| Prompt tokens | 500 | 1000 | 2000 | 3000 |
| --- | --- | --- | --- | --- |
| N = 0 | 1437 | 1885 | 2470 | 2770 |
| N = 24 | 897 | 1305 | 1728 | 2069 |
| N = 48 | 712 | 1054 | 1453 | 1750 |
| N = 96 | 557 | 843 | 1213 | 1562 |
| N = 144 | 483 | 746 | 1123 | 1464 |
| N = 192 | 477 | 744 | 1153 | 1650 |

Replies kept their rate (105 to 106 tok/s). Copies are nearly all of such a read: with N = 0 the engine's run fits 18 ms and
0.65 ms for each expert copied, at all four lengths within 11 ms. The best N lies where the CPU becomes the later of the two,
and depends on both the link and the CPU: 144 here.

With it `--short-read 256` no longer pays: leave the limit at its default of 64. N = 144, medians of 3 reads in ms:

| Prompt tokens | 80 | 100 | 150 | 250 |
| --- | --- | --- | --- | --- |
| `--short-read 256` (decode windows) | 340 | 367 | 527 | 834 |
| default 64 (one batch) | 232 | 245 | 298 | 341 |

Quality with N = 192 (the setting that gives the CPU most) on the long set below: KLD 0.0502 +/- 0.0027 against 0.0497 +/- 0.0028
without, same top-1 94.56% against 94.34%, so no measurable change. The CPU computed 1.2% of those prompts' rows; in prompts of
80 to 3000 tokens N = 144 gives it 6 to 23%, which no score covers yet. It is the arithmetic that replies already use for the
experts the card lacks.

| Setting | Flags beside the everyday start |
| --- | --- |
| `everyday`, `everyday-again` | `--prefill-cpu-share 1 --short-read 256`; the second run, last, shows how far the numbers move by themselves |
| `cpuN` | these and `--exp prefill_cpu_rows=N`; by default for N = 24, 48 and 96; `cpuN-readM` sets `--short-read M` |
| `original`, `share1` | neither flag, or only `--prefill-cpu-share 1`; with `--only` |
| `workers11`, `workers15` | `--pool-workers 11` and `15`; with `--only` |

Each start also answers six Japanese questions, for the reply rate and the share of drafts kept. The summary gives the
median read of each length and its change from `everyday`. A change within the `drift` row says nothing. `--rounds N`,
`--lengths N,N`, `--only LIST` and flags after `--` change the run; `results.json` and the logs stay in
`turing-prompt-DATE`. The CPU rounds an expert differently from the GPU, so a reply's text can differ between settings.

The last table comes from the engine log's `prompt read parts` line of each batched read. `lend` is making room among the
expert slots; `routing`, `cpu wait` and `end` are where the host waited (the GPU's own work and the copies show there);
`draft` is the draft layer's K/V, `n-gram` its table's rows and `outside` the rest of the engine's prompt time. `resident`,
`copied`, `ahead`, `used` and `on cpu` count experts over all layers. `--again DIR` prints the tables of a finished run once
more. A run made at 09b0669 needs it: each of its settings also counted the reads of the starts before it.

## Quality

`tools/turing_quality.sh MODEL.basalt [REF.safetensors]` scores the pack against its BF16 reference with the
[quality suite](precision/quality-suite.md), the same reference and settings as the published table in
[Qwen4-35B-A3B precision](precision/qwen4-35b-a3b.md#published-pack-int8-nvfp4-and-k8v5), and prints the published numbers
beside the card's. The reference (`ref_qwen4_35b_assistant.safetensors`) is fetched beside the model when it is missing and
checked against its SHA-256, and the pack's own SHA-256 says whether it is the published pack.

- **short:** the 410 conversations of up to 5,120 tokens, `--kv int8 --spec 0`, as the published table ran them (on an
  RTX 5090 with every expert in VRAM). Here the experts the card cannot hold run on the CPU and the adaptive tier moves
  them, so the score covers that path too.
- **long:** the 7 long conversations alone (8K to 31K tokens), `--quality-min-context 5120 --quality-max-context 36864`.
  The published runs give no number for them on their own, so read them against this run's short set.

`COMPARE="ENGINE FLAGS"` scores each set once more with those flags. The long set is the short way to check
`prefill_cpu_rows`: its prompts are read in batches, and the summary says how many of their rows the CPU computed.

```sh
ONLY=long COMPARE="--prefill-cpu-share 1 --exp prefill_cpu_rows=96" tools/turing_quality.sh MODEL.basalt
```

## A fine-tune's projections in the same pack

`tools/convert/splice_projections.py` makes a new pack from a published one-copy pack and the few BF16 shards a
fine-tune changed. It fits a fine-tune that touched only the dense projections and the output head, so nothing is
calibrated again and the new pack keeps the old one's layout and size. The first use is
[Qwen4-35B-A3B-ja-clean](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean), whose NOTICE lists 17 changed
tensors. Hugging Face's listed SHA-256s of its shards 1 to 30 are the base model's; 31 to 33 differ.

```sh
hf download satost112/Qwen4-35B-A3B-ja-clean config.json model.safetensors.index.json NOTICE LICENSE \
  model-00031-of-00033.safetensors model-00032-of-00033.safetensors model-00033-of-00033.safetensors --local-dir JA
(cd JA && sha256sum -c) <<'SUMS'
9d2e6a3fc221ceac62ce3cf331059a853ce613ffe7a535d9ec997a0563ea9a01  model-00031-of-00033.safetensors
5609a14bf15737ee9bc80e245c996da6ace3a78c702a538fc013dbfc9e2596d7  model-00032-of-00033.safetensors
b2a134ed40a49702d38757fa8a87a61a15d9e644f639ad47868ca7685486d735  model-00033-of-00033.safetensors
SUMS
.venv/bin/python tools/convert/splice_projections.py --splice PACK --checkpoint JA --dry-run
.venv/bin/python tools/convert/splice_projections.py --splice PACK --checkpoint JA --out NEW --expect 17
```

The dry run must list 17 tensors. The old pack is only read. The new one is read back before it gets its name: every
section against its hash, and everything outside the changed tensors against the old pack. A tensor in the shards that
would have to change but has no place in the splice (a router, a norm, a hyper-connection) stops it. The routed experts
in the shards are not compared, because the pack holds them calibrated.

`tools/japanese_check.py ask --out FILE` puts 20 Japanese questions to the running server three times each, and
`compare OLD NEW` counts the replies with simplified Chinese characters, Hangul or stray English words side by side.
The scores in [Quality](#quality) are against the original model's reference, so a fine-tune moves them by design.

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
or smaller tiles where that is less than they ask for. The hyper-connection read's stream route stages its down rows a
quarter of each K segment at a time there (each segment's chain of products unchanged), which fits four tokens, and
takes it only on `--exp hc_stream=N`; by default the read takes its encoded route at every window width. A stage only
overlaps a copy with the products, and the copies are synchronous here, so fewer stages change no sums. The verify
attention stages two of a span's four tiles, the draft attention over a wide window takes the chunked kernel, the wide
pass of the int8 head decodes one 16-row tile a block, and the decode window products take two stages and at most four
K slices.

The KV cache is int8 (the default here) or NVFP4: an FP16 cache's attention tiles do not fit, so `--kv fp16` is refused.

### Tests a Turing build does not run or that fail there

- Disabled (`cmake/tests_turing.cmake`): `gqa_attn_parity`, `gqa_far_parity` and `dense_kv_k8v5_parity` (the dense
  models' prompt attention, 80 to 100 KB a block) and `exl3_gpu_parity` (the EXL3 dequantizer). Qwen4 reads neither.
- `prefill_fp4_test` checks the FP4-rounded activations of sm_120's native product. The Ada and Turing kernel keeps
  FP16 activations, so its A4 checks fail while its output against double passes.
- `prefill_fused_iq_test` expects the v1 fused kernels for IQ-quantized experts, which are off on Turing.
- Bitwise checks against cuBLAS's BF16 product or a frozen sm_89 hash take Turing's own sums: cuBLAS runs BF16 there
  without BF16 tensor cores, and an f16 m16n8k16 runs as two k8 steps.

## Known limits

- bf16 and tf32 operands lose range on sm_75: a value past +-65504 is clamped. Model activations rarely reach it, but
  the quality suite has not been run on Turing.
- The fused prompt kernels for IQ-quantized experts need more than 64 KB; the native kernels run in their place.
- Speed is untuned: the synchronous copies give up the copy and compute overlap that `cp.async` gave.
- The prompt's BF16 projections run through cuBLAS. A card it runs no BF16 product on stops at start with that
  message rather than at the first prompt.
