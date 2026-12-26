#!/usr/bin/env bash
# Checks a Turing (sm_75) card end to end and keeps everything in one log: the system, the build, the instruction test,
# the GPU parity tests, basalt doctor, the memory plan for the largest context that keeps the expert cache, a Qwen4
# launch with greedy output compared with windows of 2 and 8 tokens, and basalt-bench. docs/turing.md says how to read it.
#
#   tools/check_turing.sh MODEL.basalt [BUILD_DIR]      (BUILD_DIR default build75)
#
# Environment: CUDACXX (default /usr/local/cuda/bin/nvcc), SKIP_BUILD=1 (use BUILD_DIR as built), SKIP_TESTS=1 (no
# ctest -L gpu, about 17 minutes), MAX_CONTEXT=N (skip the plan's choice), PREFILL=N (the bench's prompt depth, default
# 16384), OUT=DIR (default turing-check-DATE).
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 || ! -f "$1" ]]; then
  echo "usage: tools/check_turing.sh MODEL.basalt [BUILD_DIR]" >&2
  exit 2
fi
model=$(realpath "$1")
build=${2:-build75}
out=${OUT:-turing-check-$(date +%Y%m%d-%H%M%S)}
mkdir -p "${out}"
out=$(realpath "${out}")
log="${out}/check.log"
exec > >(tee -a "${log}") 2>&1

# the settings every run here shares: int8 KV and the MTP drafter (DFlash 2 is not covered on Turing yet)
engine=(--kv int8 --drafter mtp)
declare -a results=()
step() {   # step NAME COMMAND...: run it, log its time and exit code, remember the result
  local name=$1
  shift
  echo
  echo "=== ${name}: $* ($(date +%T))"
  local t0=${SECONDS}
  "$@"
  local rc=$?
  echo "=== ${name}: exit ${rc} after $((SECONDS - t0)) s"
  results+=("$(printf '%-12s %s' "${name}" "$([[ ${rc} == 0 ]] && echo ok || echo "FAILED (${rc})")")")
  return "${rc}"
}
finish() {
  echo
  echo "=== summary"
  printf '%s\n' "${results[@]}"
  [[ -n "${greedy}" ]] && echo "greedy check: ${greedy}"
  [[ -n "${ctx:-}" ]] && echo "serve with: bin/basalt serve ${model} ${engine[*]} --max-context ${ctx} --ple-io direct"
  echo "log: ${log}"
  exit "$1"
}

system() {
  git log -1 --format='commit %h %s'
  git status --short --untracked-files=no
  uname -a
  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,memory.used,pcie.link.gen.max,pcie.link.width.max,power.limit \
    --format=csv
  nvidia-smi -q -d PCIE | grep -iE 'generation|width|current' || true
  "${CUDACXX:-/usr/local/cuda/bin/nvcc}" --version | tail -n 2
  free -m
  lscpu | grep -E 'Model name|^CPU\(s\)'
  df -h "$(dirname "${model}")"
  ls -l "${model}"
}

configure_and_build() {
  CUDACXX=${CUDACXX:-/usr/local/cuda/bin/nvcc} cmake -S . -B "${build}" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON &&
    cmake --build "${build}"
}

instructions() {   # every sm_75 replacement against its CPU reference; 77 means no GPU was found
  "${build}/turing_ptx_test" | tee "${out}/turing_ptx_test.txt"
  local rc=${PIPESTATUS[0]}
  [[ ${rc} == 0 ]] && grep -q 'all passed' "${out}/turing_ptx_test.txt"
}

# The engine's dry run of the start (--gpu-plan with a model): what goes on the card and how many experts the cache
# keeps, at one context. The largest context whose cache keeps 90% of the experts it keeps at 8192 is chosen; more
# context than that takes experts off the card and slows every token.
plan() {
  local c
  for c in 8192 16384 32768 65536 131072; do
    bin/basalt --model "${model}" "${engine[@]}" --max-context "${c}" --gpu-plan >"${out}/plan-${c}.json" || return 1
  done
  ctx=$(python3 - "${out}" <<'EOF'
import json, sys
out = sys.argv[1]
rows = []
for c in (8192, 16384, 32768, 65536, 131072):
    m = json.load(open(f"{out}/plan-{c}.json")).get("memory")
    if not m:
        sys.exit("no memory plan at %d: %s" % (c, json.load(open(f"{out}/plan-{c}.json")).get("memory_reason")))
    card = m["cards"][0]
    rows.append((c, m["verdict"], card["experts"]["count"], m["experts"]["total"], card))
    gib = lambda b: b / 2**30
    print("context %6d: %-4s  experts on the card %5d of %d (%.0f%%)  weights %.2f GiB  KV %.2f GiB  workspace %.2f GiB"
          "  runtime %.2f GiB  free %.2f GiB" % (c, m["verdict"], card["experts"]["count"], m["experts"]["total"],
          100 * card["experts"]["share"], gib(card["weights"]), gib(card["kv"]["bytes"]), gib(card["workspace"]),
          gib(card["runtime"]), gib(card["free"])), file=sys.stderr)
print("largest int8 context that starts: %s" % m.get("largest_context", {}).get("int8"), file=sys.stderr)
base = rows[0][2]
ok = [c for c, verdict, n, _, _ in rows if verdict != "no" and n >= 0.9 * base]
if not ok:
    sys.exit("even 8192 cells do not start")
print(ok[-1])
EOF
)
  [[ -n "${ctx}" ]] && echo "chosen: --max-context ${ctx}"
}

# A Qwen4 start on a chat prompt (this pack needs --spec 2 or more on a one-shot run), four times:
#   served   --spec 8 as a server runs it (the adaptive tier moves experts between VRAM and RAM as it goes)
#   fixed-a  --spec 8 with the expert placement held (--reproducible --adapt-every 0, the served run's cache size)
#   fixed-b  the same again: the same tokens, or the card's arithmetic is not repeatable
#   fixed-2  --spec 2 with the same placement: the same tokens, or the verify window's width changes the sums
# The GPU and the CPU round an expert differently, so the served run may part from the fixed ones; the fixed runs
# must not part from each other. A split is reported and the bench still runs; only a run without tokens fails here.
greedy=""
run_one() {   # run_one NAME FLAGS...: one start; its log, its tokens and their text
  local name=$1
  shift
  bin/basalt --model "${model}" "${engine[@]}" --max-context "${ctx}" --tokens-file data/bench/conv.ids --max-new 96 \
    --stop-eos "$@" >"${out}/launch-${name}.txt" 2>&1
  local rc=$?
  [[ "${name}" == served ]] || grep -E '^(output|decode|prefill|speculation|verify window) ' "${out}/launch-${name}.txt" |
    sed "s/^/  ${name}: /"
  sed -n 's/^output *: *//p' "${out}/launch-${name}.txt" | tail -n 1 | tr ' ' '\n' | sed '/^$/d' >"${out}/tokens-${name}.txt"
  return "${rc}"
}
launch() {
  rm -f "${out}/greedy.txt"
  run_one served --spec 8 || { cat "${out}/launch-served.txt"; echo "the served run failed"; return 1; }
  cat "${out}/launch-served.txt"
  [[ -s "${out}/tokens-served.txt" ]] || { echo "no tokens came out: ${out}/launch-served.txt"; return 1; }
  local slots
  slots=$(sed -n 's/.*expert cache \([0-9][0-9]*\) slots.*/\1/p' "${out}/launch-served.txt" | head -n 1)
  [[ -n "${slots}" ]] || { echo "no expert cache size in the served run's log"; return 1; }
  local fixed=(--reproducible --adapt-every 0 --expert-cache "${slots}")
  local r
  for r in "fixed-a 8" "fixed-b 8" "fixed-2 2"; do
    set -- ${r}
    run_one "$1" --spec "$2" "${fixed[@]}" && [[ -s "${out}/tokens-$1.txt" ]] && continue
    tail -n 20 "${out}/launch-$1.txt"
    greedy="not checked: the ${1} run gave no tokens (the bench still runs)"
    return 0
  done
  python3 - "${model}" "${out}" <<'PY'
import json, sys
sys.path.insert(0, "tools")
from model_file import ModelFile

model, out = sys.argv[1], sys.argv[2]
runs = ["served", "fixed-a", "fixed-b", "fixed-2"]
tok = {r: [int(x) for x in open(f"{out}/tokens-{r}.txt").read().split()] for r in runs}

# the pack's byte-level BPE vocabulary, read back to text (special tokens as they are spelled)
mf = ModelFile(model)
vocab = json.loads(mf.read("tokenizer/vocab.json"))
piece = {i: t for t, i in vocab.items()}
added = set()
if "tokenizer/tokenizer.json" in mf.sections:
    for a in json.loads(mf.read("tokenizer/tokenizer.json")).get("added_tokens", []):
        piece[a["id"]] = a["content"]
        added.add(a["id"])
bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
cs = bs[:]
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + len(cs) - 188)
byte_of = {chr(c): b for b, c in zip(bs, cs)}
def text(ids):
    raw = bytearray()
    for i in ids:
        p = piece.get(i, f"<{i}>")
        # an added (special) token is spelled as it is; a vocabulary piece maps each character back to its byte
        raw += p.encode() if i in added or any(ch not in byte_of for ch in p) else bytes(byte_of[ch] for ch in p)
    return raw.decode("utf-8", "replace")

def first_split(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))

print("the served run's reply:")
print("  " + text(tok["served"]).replace("\n", "\n  "))
verdict = []
for a, b, what in (("fixed-a", "fixed-b", "the same run twice"), ("fixed-a", "fixed-2", "windows of 8 and 2 tokens"),
                   ("served", "fixed-a", "the served run and the fixed placement")):
    i = first_split(tok[a], tok[b])
    if i is None:
        line = f"{what}: the same {len(tok[a])} tokens"
    else:
        line = f"{what}: the same first {i} tokens, then {a} {tok[a][i:i+1]} and {b} {tok[b][i:i+1]}"
        print(f"  {a} from token {i}: " + text(tok[a][i:]).replace("\n", " "))
        print(f"  {b} from token {i}: " + text(tok[b][i:]).replace("\n", " "))
    print(line)
    verdict.append(i is None)
same_twice, same_widths, same_served = verdict
if same_twice and same_widths:
    v = "ok: the fixed runs agree" + ("" if same_served else "; the served run parts from them (the adaptive tier's GPU/CPU rounding)")
elif not same_twice:
    v = "SPLIT: the same fixed run gave other tokens the second time (not repeatable)"
else:
    v = "SPLIT: windows of 2 and 8 tokens give other tokens with the placement held (the width changes the sums)"
print("greedy check: " + v)
open(f"{out}/greedy.txt", "w").write(v + "\n")
PY
  [[ -s "${out}/greedy.txt" ]] || echo "greedy check: the tokens could not be compared (see the error above)"
  greedy=$(cat "${out}/greedy.txt" 2>/dev/null)
  return 0
}

# the three decode fixtures and one prompt depth, with the card sampled every second beside it (VRAM, power, clocks,
# temperature, PCIe throughput)
bench() {
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu,pcie.link.gen.current,pcie.link.width.current \
    --format=csv -l 1 >"${out}/gpu-samples.csv" 2>/dev/null &
  local smi=$!
  bin/basalt-bench --model "${model}" -t conv,struct,prose -p "${PREFILL:-16384}" --logs "${out}/bench-logs" -- "${engine[@]}"
  local rc=$?
  kill "${smi}" 2>/dev/null
  wait "${smi}" 2>/dev/null
  python3 - "${out}/gpu-samples.csv" <<'EOF'
import csv, sys
rows = list(csv.reader(open(sys.argv[1])))[1:]
if rows:
    num = lambda r, i: float(r[i].split()[0])
    print("during the bench: VRAM peak %.0f MiB, power peak %.0f W, temperature peak %.0f C, %d samples"
          % (max(num(r, 1) for r in rows), max(num(r, 3) for r in rows), max(num(r, 5) for r in rows), len(rows)))
EOF
  return "${rc}"
}

step system system
if [[ "${SKIP_BUILD:-0}" != 1 ]]; then
  step build configure_and_build || finish 1
fi
# no card, or a wrong instruction: nothing past here can be trusted
step instructions instructions || finish 1
[[ "${SKIP_TESTS:-0}" == 1 ]] || step gpu-tests ctest --test-dir "${build}" -L gpu --output-on-failure
step doctor bin/basalt doctor "${model}"
if [[ -n "${MAX_CONTEXT:-}" ]]; then
  ctx=${MAX_CONTEXT}
  echo "--max-context ${ctx} (MAX_CONTEXT)"
else
  step plan plan || finish 1
fi
step launch launch || finish 1
step bench bench
failed=0
for r in "${results[@]}"; do [[ "${r}" == *FAILED* ]] && failed=1; done
finish "${failed}"
