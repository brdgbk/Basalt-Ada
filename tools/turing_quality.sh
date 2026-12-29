#!/usr/bin/env bash
# Scores Qwen4-35B-A3B on a Turing card against its BF16 reference (the quality suite, docs/precision/quality-suite.md),
# into one log, next to the numbers published for the same pack and reference (docs/precision/qwen4-35b-a3b.md):
#   pack     the pack's SHA-256 against the published pack's: the published numbers are comparable only if they match
#   short    the 410 conversations of up to 5,120 tokens, as the published table ran them (--kv int8 --spec 0)
#   long     the 7 long conversations (8K to 31K tokens: many news articles and one question), at --max-context 36864
#
#   tools/turing_quality.sh MODEL.basalt [REF.safetensors]
#
# COMPARE="ENGINE FLAGS" scores each set twice, without and with those flags: the same card, pack and conversations.
#
# REF defaults to ref_qwen4_35b_assistant.safetensors beside the model, fetched from the jesdga/basalt-quality-v2
# dataset on Hugging Face when it is not there, and checked against its published SHA-256. Environment: ONLY=LIST (some
# of pack,short,long; default all), OUT=DIR (default turing-quality-DATE), REF_URL=URL (where to fetch the reference).
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 || ! -f "$1" ]]; then
  echo "usage: tools/turing_quality.sh MODEL.basalt [REF.safetensors]" >&2
  exit 2
fi
model=$(realpath "$1")
ref=${2:-$(dirname "${model}")/ref_qwen4_35b_assistant.safetensors}
ref_sha=6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957
pack_sha=82d6bdee6ec49ecf56ba38c55265d698d0954070ca8089c368820c14bfdd9371
url=${REF_URL:-https://huggingface.co/datasets/jesdga/basalt-quality-v2/resolve/main/qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors}
out=${OUT:-turing-quality-$(date +%Y%m%d-%H%M%S)}
mkdir -p "${out}"
out=$(realpath "${out}")
log="${out}/quality.log"
exec > >(tee -a "${log}") 2>&1
want() { [[ ",${ONLY:-pack,short,long}," == *",$1,"* ]]; }

echo "=== system ($(date +%T))"
git log -1 --format='commit %h %s'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo
echo "=== reference ($(date +%T))"
if [[ ! -f "${ref}" ]]; then
  echo "fetching ${url}"
  curl -fL --retry 3 -o "${ref}.part" "${url}" && mv "${ref}.part" "${ref}" ||
    { echo "the fetch failed: download the file by hand and pass it as the second argument"; exit 1; }
fi
ref=$(realpath "${ref}")
got=$(sha256sum "${ref}" | cut -d' ' -f1)
if [[ "${got}" == "${ref_sha}" ]]; then
  echo "reference ok: ${ref}"
else
  echo "reference SHA-256 ${got} is not the published ${ref_sha}: the published numbers do not apply"
fi

if want pack; then
  echo
  echo "=== pack ($(date +%T))"
  got=$(sha256sum "${model}" | cut -d' ' -f1)
  if [[ "${got}" == "${pack_sha}" ]]; then
    echo "pack: the published pack (${got})"
  else
    echo "pack: SHA-256 ${got}, not the published pack's ${pack_sha}; its numbers are a guide only"
  fi
fi

quality() {   # quality NAME BENCH_ARGS... -- ENGINE_FLAGS...: one engine start, its quality lines
  local name=$1
  shift
  echo
  echo "=== ${name} ($(date +%T))"
  bin/basalt-bench --model "${model}" --quality "${ref}" --quality-role assistant --quality-boot 2000 \
    --logs "${out}/bench-${name}" "$@" | tee "${out}/bench-${name}.txt"
}

compare() {   # compare NAME ARGS...: the set, and once more with COMPARE's flags
  quality "$@"
  [[ -n "${COMPARE:-}" ]] || return 0
  local name=$1
  shift
  # shellcheck disable=SC2086  # flags, split at the spaces
  quality "${name}-compare" "$@" ${COMPARE}
}

# the published table: RTX 5090, every expert in VRAM, release 403d679576 (docs/precision/qwen4-35b-a3b.md)
want short && compare short --quality-max-context 5120 -- --kv int8 --spec 0 --max-context 5120
# the long set's rows, scored alone; the published runs give no number for them on their own
want long && compare long --quality-min-context 5120 --quality-max-context 36864 -- --kv int8 --spec 0 --max-context 36864

echo
echo "=== summary"
[[ -n "${COMPARE:-}" ]] && echo "-compare: with ${COMPARE}"
for name in short short-compare long long-compare; do
  [[ -f "${out}/bench-${name}.txt" ]] || continue
  echo "${name}:"
  # the prompts read in batches, and how much of them the CPU computed (the engine's own lines)
  grep -rhoE 'prompt read parts: [0-9]+ tokens.* on the CPU with [0-9]+ rows' "${out}/bench-${name}" 2>/dev/null |
    awk '{ t += $4; r += $(NF-1); if ($(NF-1) > 0) c++ } END { if (NR) printf "  prompt reads %d (%d tokens), %d with rows on the CPU: %d rows of %d\n", NR, t, c, r, t * 320 }'
  grep -E '^(rows|KLD mean|  median|same top-1|PPL|quality suite failed)' "${out}/bench-${name}.txt" | sed 's/^/  /'
done
echo "published, short (410 conversations): KLD mean 0.07141 +/- 0.00381, median 0.000409, p99 1.188, same top-1 93.66 +/- 0.26%, PPL ratio 1.0468 +/- 0.0027"
echo "log: ${log}"
