# Turing (sm_75)

The `sm75` branch builds Basalt-Ada for a Turing GPU of compute capability 7.5 (RTX 20-series, such as the RTX 2080 Ti).
A build is for one compute capability, so a 7.5 build runs on Turing only and an 8.9 build is unchanged.

The first target is Qwen4-35B-A3B with its MTP draft. DFlash 2 runs but is slower there
([Another drafter](#another-drafter)). Image input is not covered yet.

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

| Setting | Flags |
| --- | --- |
| `everyday` | `--prefill-cpu-share 1 --exp prefill_cpu_rows=144` beside `--kv int8 --drafter mtp --max-context 65536 --ple-io direct` |
| `before` | the same flags on the engine of `--before ENGINE`, a build of an earlier commit |
| `cpuN`, `cpuN-readM` | `prefill_cpu_rows=N`, and with `--short-read M` |
| `original`, `share1` | neither flag, or only `--prefill-cpu-share 1` |
| `SETTING+ahead`, `+q8`, `+workersN` | the setting with `--exp read_ahead=1`, `--exp hc_q8=1`, `--pool-workers N`; they combine |
| `SETTING-again` | the setting once more, last: how far the numbers move by themselves |

The tables above come from runs up to 596e5b8, whose `everyday` was `--prefill-cpu-share 1 --short-read 256`.

Each start also answers six Japanese and three English questions, `--reply-rounds` times (2), for the reply rate, the ms a
decode window and the share of drafts kept. A window's ms moves less than the rate, which also carries how many drafts were
kept. The summary gives the median read of each length and its change from the first setting. A change within the `drift` row
says nothing. `--rounds N`, `--lengths N,N`, `--only LIST` and flags after `--` change the run; `results.json` and the logs
stay in `turing-prompt-DATE`. The CPU rounds an expert differently from the GPU, so a reply's text can differ between settings.

The last table comes from the engine log's `prompt read parts` line of each batched read. `lend` is making room among the
expert slots; `routing`, `cpu wait` and `end` are where the host waited (the GPU's own work and the copies show there);
`draft` is the draft layer's K/V, `n-gram` its table's rows and `outside` the rest of the engine's prompt time. `resident`,
`copied`, `ahead`, `used` and `on cpu` count experts over all layers. `--again DIR` prints the tables of a finished run once
more. A run made at 09b0669 needs it: each of its settings also counted the reads of the starts before it.

## Draft vocabulary

The MTP drafter proposes only the tokens of a list in the pack and up to 512 more that the conversation brought up. Every draft
step reads one 2 KB head row for each of them, so a list can cost speed by lacking tokens or by being long. The lists differ:

| List | Base tier | Added tier | Rows a draft step reads |
| --- | --- | --- | --- |
| the 2080 Ti's pack (Qwen4-35B-A3B and its ja-clean splice) | 40,282 | 65,774 | 40,794, or 106,568 for 32 windows after a token of the added tier |
| `data/draft-vocab/qwen4-mtp.txt`, for packs converted with this repository | 24,000 | none | 24,512 |

On the card 57% of the drafts are kept in Japanese replies and 65% in English ones. Gaps in the list are not the reason: of 36
Japanese replies (temperature 0.7, top_p 0.8) the pack's list lacked 0.2% of the tokens when they came, so filling it could give
about 0.1%. That count took a token of the added tier as always readable, which it is not; the tool now follows the tier.

The length does cost. Japanese keeps the added tier open 99% of the time, so a step read 106,106 rows. Measured on the card on
December 29 (29 questions, twice each; the change is from the mean of the pack's first and last start):

| List | Rows a step | Japanese | Drafts kept, Japanese | English | Code | Tool calls |
| --- | --- | --- | --- | --- | --- | --- |
| the pack's, first and last | 106,122 and 106,140 | 106.5 and 106.7 tok/s | 57.0% and 56.8% | 116.0 and 118.3 | 138.5 and 139.0 | 154.1 and 133.5 |
| `short`, 31,000 tokens | 31,284 | 112.9, +5.7% +/- 0.8 | 56.7% | +1.8% +/- 1.7 | +0.7% +/- 2.1 | -3.9% +/- 5.7 |
| `ship`, 24,000 tokens | 24,512 | 105.5, -1.4% +/- 0.9 | 46.2% | +1.0% +/- 3.0 | -7.4% +/- 2.7 | -2.2% +/- 5.4 |

`short` is the list to use. `ship` lacked 43% of the Japanese tokens when they came and `short` 4.5%. Tool calls are undecided:
the pack's own two starts were 15% apart, on 3 questions. Code replies kept fewer drafts with `short`, 67% against 71%, at the
same speed.

`tools/turing_draft_vocab.py MODEL.basalt` makes the lists and measures them. Stop the running server first.

1. The model answers 36 Japanese requests. The tool counts the tokens the list lacked when they came and the rows a step read.
   It ends there when a list without gaps could give less than 2% (`--stop-below`) and the pack's list is not long.
2. The model answers 144 more. `short` is the repository's list and the tokens of these replies, `ship` the repository's list
   alone. `--lists` also takes `add` and `tier`, which add the tokens to the pack's list, and `shortN`, `addN` and `tierN` for the
   N most used tokens.
3. Each list, with the pack's own first and last, gets a fresh server and 29 questions that were not used to make a list: 20 in
   Japanese, 3 in English, 3 for code, 3 for tool calls, twice each. The table gives the rate's mean change over the questions
   with its standard error, and the last lines name the list to use, if one is clearly faster and slows no other group.

At 108 tokens a second the first step takes about 3 minutes and the whole run about 30; the one above took 27.

A list changes what is proposed, not which tokens the model accepts. Greedy replies are the same with any list, and sampled ones
keep the model's distribution, but the same seed can give another text. `--draft-vocab FILE` turns a list on; without it the
server uses the pack's.

## Another drafter

`tools/turing_drafter.py MODEL.basalt OTHER...` times replies with other drafters beside the MTP one in use. OTHER is a drafter the
pack holds (`dflash2`, `dmtp`) or another `.basalt` file. Each gets a fresh server and the 29 questions of
[Draft vocabulary](#draft-vocabulary), with MODEL first and last, so the table shows the drift beside the changes. It writes to no
model file. Words after `--` go to every server, such as `--draft-vocab FILE`. One that does not start is named as failed and the run
goes on.

A retrained MTP layer of the same shape goes into a one-copy pack with the converter:

```sh
.venv/bin/python tools/convert/convert.py --splice PACK --mtp --checkpoint DIR --out NEW
```

DIR needs `config.json` and the shards that hold `mtp.*` tensors. PACK is only read, and every section keeps its size, so as many
experts fit on the card as before. The drafter proposes and the model decides, so the model's weights and the distribution of
its replies stay.

Measured on the card on December 30, every start with `short.i32` of [Draft vocabulary](#draft-vocabulary); 29 questions, twice
each, the change from the mean of the first and last start:

| Drafter | Japanese | Drafts kept, Japanese | English | Code | Tool calls |
| --- | --- | --- | --- | --- | --- |
| the pack's MTP, first and last | 113.4 and 113.0 tok/s | 55.9% and 56.7% | 118.5 and 117.0 | 137.5 and 139.7 | 161.0 and 141.7 |
| MTP retrained on Japanese | 119.7, +5.8% +/- 0.8 | 65.8% | +0.0% +/- 1.6 | +6.2% +/- 1.5 | +12.3% +/- 1.7 |
| the pack's DFlash 2 | 102.1, -10.3% +/- 1.1 | 53.1% | -2.8% +/- 2.8 | +2.6% +/- 2.0 | -17.5% +/- 5.6 |

The retrained layer is the `mtp.*` tensors of
[Qwen4-35B-A3B-Tegiwa-JA-uncensored](https://huggingface.co/rSalone/Qwen4-35B-A3B-Tegiwa-JA-uncensored) (Apache-2.0, shards 31 to
33), spliced into the ja-clean pack; nothing else of that model is used. It is the one to use. It left the same 4,046 experts on
the card. The tool-call numbers are weak: the pack's own two starts were 13% apart. DMTP has not run on the card.

## Changes taken from upstream

These came after the commit this branch started from (349ca9f79). Each is a commit of its own here. Upstream describes them all as
keeping the arithmetic.

| Upstream | What changes | Switch |
| --- | --- | --- |
| 0d7ee9770 | while a layer waits for the CPU's experts, the next layer's weights are read into L2 | `--exp read_ahead=1`, off |
| 714ed48f, its `hc_fp8_mix` part | the hyper-connection read of up to 16 tokens writes its q8_1 rows itself: a launch less a read | `--exp hc_q8=1`, off |
| f99ebc95, f07c2143 | fewer barriers in that read's combine and down kernels | always on |
| 7e561fd5 | NVFP4 rows on AVX-512 read the activation in the order of the weights | always on |
| ef33fb92 | the CPU pool's threads start on different experts | always on |
| 7824d29b | with one slot a prompt read keeps its own buffers where it left 1 GiB free before | always on |

On a 2.3 GHz server Xeon with 3 workers, the two CPU changes together took an expert's single row from 111 to 71 us, two rows
from 48 to 42 us each and 64 rows from 16.0 to 14.9 us each. Replies mostly send the CPU one or two rows an expert.

On the 2080 Ti none of them made replies faster. `tools/turing_prompt.py MODEL.basalt --before bin/basalt-before` against the
engine of 596e5b8 (Qwen4-35B-A3B ja-clean, two rounds of six Japanese and three English replies; changes from the mean of the
old engine's first and last start, which were 1.0% and 0.6% apart):

| Setting | Japanese tok/s | ms/window | drafts/window | English tok/s | ms/window | drafts/window |
| --- | --- | --- | --- | --- | --- | --- |
| old engine, first and last | 109.2, 108.1 | 16.36, 16.52 | 1.39 | 118.6, 117.8 | 20.33, 20.46 | 2.17 |
| new engine | 108.6 (-0.0%) | 16.44 | 1.39 | 118.1 (-0.1%) | 20.42 | 2.17 |
| `read_ahead=1` | 107.2 (-1.3%) | 16.18 | 1.30 | 117.3 (-0.8%) | 19.51 | 2.01 |
| `hc_q8=1` | 108.4 (-0.2%) | 16.47 | 1.39 | 118.1 (-0.1%) | 20.41 | 2.17 |
| both | 107.2 (-1.3%) | 16.19 | 1.30 | 117.2 (-0.8%) | 19.52 | 2.01 |
| both, `--pool-workers 11` | 106.9 (-1.6%) | 16.23 | 1.30 | 116.8 (-1.2%) | 19.59 | 2.01 |

- The old engine, the new one and `hc_q8=1` kept the same share of drafts and read every prompt with the same split of experts,
  as builds with the same results would.
- `read_ahead=1` did not: it offered fewer drafts and split the prompts' experts differently, the same way in all three
  starts that had it. Its windows are shorter by about what the missing drafts cost, so they show no gain from L2. Whether its
  results differ in bits here or only the time at which experts change places does is not known. Leave it off.
- Prompts of 500 to 3000 tokens moved by at most 3%. `read_ahead=1` made 100 tokens 9% slower (337 to 368 ms).
- The CPU changes' gain on the Xeon did not carry over. The reason is not measured.

The output of `hc_fp8_mix_ref_parity` and `dec_commit_parity` for this build has not been seen, so the bits are not
confirmed on the card.

Left out: 0a7208ec (router and expert plan in one launch) needs every expert in VRAM and about 99 KB of shared memory a block;
66f715ca2 (int8 prompt experts below sm_100) touches prompts only and collides with this branch's own path; 13b68d82 (worker count
by trial) collides in ten files, and `--pool-workers` already sets the count by hand; 14f77c08 changes a route Turing does not take.

### Picks of December 31

Read against upstream up to bfaaa75ab and the Ada fork's main up to d19f97344 (0.12.0), for one card, one slot, Qwen4 with NVFP4
experts and the MTP drafter. Everything here is always on.

| Upstream | What changes |
| --- | --- |
| dd1a20aeb | the n-gram rows read ahead for the next drafts belong to the chat being decoded. Before, a reply's windows found none of theirs read ahead and waited for the SSD |
| c69064cb2 | the last piece of a prompt does not gather its n-gram rows twice |
| 73561cd6e | the experts a long prompt pushed out of VRAM come back in the order the reply uses them |
| 59b6c3a7e | the VRAM a long chat's KV took goes back to the expert cache once the chat is dropped, in 8 MiB pieces |
| ee10d62e3 | the router and peer kernels fence towards the host once a launch, not once a block |
| ab6f1fa3b | E2M1 weights widen to FP16 by byte permutes instead of a table in memory, the same values for every code |
| 25f844cca, f06b381f0, b45bbe463, 41814ae58 | missing barriers in the sampler, the head's draft ranks, the expert tiles and the hyper-connection read |
| 559bbe58b | a CPU worker that wakes late no longer reads the pool's mode while it changes |
| 5a0bcb757 | a token drawn again because the grammar refused the first one takes a fresh random number. It took the refused one's, which favored some of the allowed tokens |
| d0be55826 | the first draft the grammar refuses still gives its place in the window to the token drawn there |
| 214461c45 | a long streamed argument is not searched from its start at every token |
| c0ba628be | a card that drops off the bus is named in the error, and failed restarts wait longer each time |
| 1f83d83f2 | a slow SSD read that still arrives does not count as a stall |
| 95800cd12, db14bdf1d | with `--conversation-cache-mib`, a chat resumed from an earlier turn is found at that turn, not only at its start |

On the 2080 Ti (70665adc3 against f8c69c031, Qwen4-35B-A3B ja-clean with the Japanese MTP weights and the short draft vocabulary,
the old engine first and last):

| | old engine, first and last | new engine |
| --- | --- | --- |
| Japanese replies, tok/s | 121.2, 120.5 | 122.9 (+1.7%) |
| English replies, tok/s | 121.4, 121.1 | 123.2 (+1.6%) |
| 100 tokens read, ms | 327, 326 | 361 (+11%) |
| 1000 tokens read, ms | 764, 764 | 800 (+5%) |
| 500, 2000 and 3000 tokens read | | +1% each |

The share of drafts kept did not move. The first round of prompts took as long as before; the later rounds, whose short prompts
follow a 3000-token one, are where the time went. That fits 59b6c3a7e, which unmaps a long chat's KV when a shorter one comes, but
the commits were not timed one by one. `tools/turing_behavior.py`: 38 of 42 tool calls as asked against 37 before, none broken, and
8 of 8 facts at every length to 61,958 tokens. Of 37 GPU tests on the kernels touched, 31 passed, 5 do not run on this card and
`dec_commit_lazy` failed on a timing (see [below](#tests-a-turing-build-does-not-run-or-that-fail-there)).

Tests that need upstream's later files were left out of 41814ae58, c0ba628be and c69064cb2. 95800cd12 and db14bdf1d are written
against this branch's cache.

Left out:

- **All of 0.12.0:** a trial merge of the fork's main stops in 63 files, many of them kernels that would need sm_75 code and 64 KB of
  shared memory again. Upstream's own figures for Qwen4 on one card moved by 2 to 3% from 0.10 to 0.11.
- **f05e0ba87** (the decode thread reads the n-gram rows from the SSD itself): rewrites the reader's threads, a day old when read, and
  half of what it saves comes from reader threads this branch does not have.
- **10f5bbd33** (a small bias of drafts at a temperature above 0): conflicts in eight files, among them the sampler's.
- **ab7517c29** (past 2051 tokens the newest 1 to 3 cells are always attended): changes the selection kernels, and upstream's scores
  before and after are the same within their error.
- **dda17f1ae** (the prompt's FP16 products below sm_90): prompts only, and this branch has its own path there.
- **Fixes for what does not run here:** several slots, DFlash 2, mixed-size or EXL3 packs, a KV cache streamed from RAM, other models.

### Tool calls and the server

These fix replies, not speed, and touch no kernel. The first column is upstream's commit.

| Upstream | What failed on this branch before |
| --- | --- |
| 90ef86c52, 0a021edb5 | a text argument left empty and closed after one newline was refused, so a `patch` that deletes text or a write of an empty file went on into the next argument |
| 541a7347b | a JSON object with 5 or 6 required keys had to come in the declared order |
| 5e0844276 | `1e-05` was refused after `1e-0` |
| 581385de7 | a tool schema whose `allOf` merges the object it sits in crashed the engine; the request is refused now |
| 0b6f9bf1a, 3c4ffc058 | `"$ref": "#"` in a response format was refused; a property such as `date_time` replaced a built-in rule |
| edd001cb3 | text behind a `$ref` to a string was read as JSON: `1.10` became 1.1 |
| 45aab15e6 (Qwen4 part), b38b9f9b5 | with `--no-grammar`, an argument that quotes the end of a call, and a call that ends inside an argument |
| 09ba19058, 30161e448, 79afb4ee1 | half of a surrogate pair in a prompt or in a call's arguments ended the request with an error |

Not needed here: 51bead446 and d9ee64807 mend a rule limit that a922b536f set after this branch started, and 12 tools of 50 bounded
lists each parse here in 0.2 s; eaa4a0a75 and 2e3f08412 concern calls written as one JSON object, which Qwen4's are not; 330d87d52
concerns several slots. Left out: 4e8150fc8 (a stop that arrives before its request starts) changes the command loop's threads and
could not be tried on a card.

## Behavior

`tools/turing_behavior.py MODEL.basalt` checks what a pack says. Stop the running server first. It fits a pack whose weights were
changed, which the score below does not.

- **recall:** chats of 8,000 to 62,000 tokens (`--lengths`) with tools offered, eight facts spread from start to end among look-alikes.
  Three turns ask for four facts, the other four, and a tool call with one of them.
- **tools:** 14 requests with one right answer, among them an empty argument, an empty choice, nested objects, `1e-05`, `1.10`, code,
  two calls at once, a list of 53 tools and a run of several turns. Each comes whole, streamed, and streamed with thinking.

`broken` is a reply no client can use (an error, a call cut off or left as text, arguments that break the schema) and points at the
engine or the server. `other` is a sound reply that is not the one asked for and mostly the model's choice. `--before ENGINE` repeats
the tool part with an earlier build of the engine under the same Python server.

On the 2080 Ti (f8c69c031, a Japanese fine-tune of Qwen4-35B-A3B, `--before` the build without these fixes; one run, 4 minutes):

- **recall:** 8 of 8 facts and the tool call at all five lengths, 7,986 to 61,958 tokens. The longest was read in 20.1 s, and the
  later turns reused 99-100% of it.
- **tools:** 38 of 42 as asked against 35 of 42 before, none broken in either. The difference is `1e-05`, which the earlier engine
  turned into `1.0` three times of three. The four others are the model's: it made the empty file with `touch` (three times) and
  read the file before a deletion (once). So a `write_file` with empty content has not run on the card.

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
ONLY=long COMPARE="--prefill-cpu-share 1 --exp prefill_cpu_rows=144" tools/turing_quality.sh MODEL.basalt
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
- `dec_commit_lazy` can fail with "L2 does not speed the projection up (no power)" while the state is right. It asks a repeat of an
  8.9 MB projection to take at most 75% of its time from memory. The card's L2 is smaller than that, and it took 82% (23.3 against
  28.4 us) in one run. The test also covers `--exp read_ahead=1`, which is off.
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
