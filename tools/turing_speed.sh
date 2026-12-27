#!/usr/bin/env bash
# Times Qwen4 on a Turing card under the settings the speed work compares, into one log (docs/turing.md, "Speed"):
#   oneshot  a 96-token one-shot start, three ways: the adaptive swaps as the link allows (the default), at the full
#            count of 96 a round (the default before), and with the swaps off
#   short    the server path's replies cut at 96 tokens (basalt-bench --max-reply 96), the same three ways
#   long     the server path's full fixtures: the default, the swaps off, and --max-context 32768
#   swaps    the full fixtures with at most 4, 8, 16 and 24 adaptive swaps a round (8 is the default on a 2.9 GB/s link)
#   stages   a server run with --decode-timing (whom the verify waited on) and one with --profile (the GPU stages)
#   hc       the chat and prose fixtures with each of the three hyper-connection reads (--exp hc_read=1|2|3: plain,
#            split, staged; the same bits, staged is the default)
#
#   tools/turing_speed.sh MODEL.basalt
#
# Environment: MAX_CONTEXT=N (default 65536, what tools/check_turing.sh picks for 11 GB), REPS=N (the short replies'
# repetitions, default 3), LONG_REPS=N (the full fixtures', default 2), ONLY=LIST (some of oneshot,short,long,swaps,stages,hc;
# default all, about 30 minutes; ONLY=stages,hc about 6), OUT=DIR (default turing-speed-DATE).
set -uo pipefail
cd "$(dirname "$0")/.."

if [[ $# -lt 1 || ! -f "$1" ]]; then
  echo "usage: tools/turing_speed.sh MODEL.basalt" >&2
  exit 2
fi
model=$(realpath "$1")
ctx=${MAX_CONTEXT:-65536}
out=${OUT:-turing-speed-$(date +%Y%m%d-%H%M%S)}
mkdir -p "${out}"
out=$(realpath "${out}")
log="${out}/speed.log"
exec > >(tee -a "${log}") 2>&1

engine=(--kv int8 --drafter mtp --max-context "${ctx}")
declare -A ways=([link]="" [full]="--adapt-swaps 96" [off]="--adapt-every 0")
summary=()
want() { [[ ",${ONLY:-oneshot,short,long,swaps,stages,hc}," == *",$1,"* ]]; }

echo "=== system ($(date +%T))"
git log -1 --format='commit %h %s'
nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader

# one start, 96 tokens of the chat fixture at windows of up to 8 tokens; the decode rate and what the tier did
want oneshot && echo && echo "=== oneshot ($(date +%T))"
want oneshot && for way in link full off; do
  for n in 1 2; do
    # shellcheck disable=SC2086
    bin/basalt --model "${model}" "${engine[@]}" ${ways[${way}]} --tokens-file data/bench/conv.ids --max-new 96 \
      --stop-eos --spec 8 >"${out}/oneshot-${way}-${n}.txt" 2>&1
    rate=$(sed -n 's/^decode .*->  *\([0-9.]*\) tok\/s.*/\1/p' "${out}/oneshot-${way}-${n}.txt")
    swaps=$(sed -n 's/^adaptive tier *\([0-9]*\) experts swapped.*/\1/p' "${out}/oneshot-${way}-${n}.txt")
    cap=$(sed -n 's/.*adaptive tier: at most \([0-9]*\) swaps a round.*/\1/p' "${out}/oneshot-${way}-${n}.txt")
    line=$(printf 'oneshot %-5s run %d: %s tok/s, %s experts swapped%s' "${way}" "${n}" "${rate:-?}" "${swaps:-0}" \
      "${cap:+ (at most ${cap} a round)}")
    echo "${line}"
    summary+=("${line}")
  done
done

bench() {   # bench NAME BENCH_ARGS... -- ENGINE_FLAGS...: one engine start; its table into the summary
  local name=$1
  shift
  echo
  echo "=== ${name} ($(date +%T))"
  bin/basalt-bench --model "${model}" --logs "${out}/bench-${name}" "$@" | tee "${out}/bench-${name}.txt"
  local row
  while IFS= read -r row; do summary+=("$(printf '%-12s %s' "${name}" "${row}")"); done \
    < <(grep -E '^\| (tg|pp)' "${out}/bench-${name}.txt")
  local cap
  cap=$(grep -ho 'adaptive tier: at most [0-9]* swaps a round' "${out}/bench-${name}"/*.log 2>/dev/null | head -n 1)
  [[ -n "${cap}" ]] && echo "engine: ${cap}"
}

want short && for way in link full off; do
  # shellcheck disable=SC2086
  bench "short-${way}" -t conv,struct,prose --max-reply 96 -r "${REPS:-3}" -- "${engine[@]}" ${ways[${way}]}
done
if want long; then
  bench long-link -t conv,struct,prose -r "${LONG_REPS:-2}" -- "${engine[@]}"
  bench long-off -t conv,struct,prose -r "${LONG_REPS:-2}" -- "${engine[@]}" --adapt-every 0
  bench long-32k -t conv,struct,prose -r "${LONG_REPS:-2}" -- --kv int8 --drafter mtp --max-context 32768
fi
want swaps && for n in 4 8 16 24; do
  bench "swaps-${n}" -t conv,struct,prose -r "${LONG_REPS:-2}" -- "${engine[@]}" --adapt-swaps "${n}"
done

# the decode windows' GPU stages (ms a window), the host's phases and the window's parts, one set of lines a request;
# --profile adds a stamp between stages, so its rates are not the ones above
if want stages; then
  bench split -t conv,struct -- "${engine[@]}" --decode-timing
  bench stages -t conv -- "${engine[@]}" --profile --decode-timing
  for name in split stages; do
    echo
    echo "=== ${name} from the engine's log"
    grep -hE 'basalt decode (split|GPU stages|timing|host)' "${out}/bench-${name}"/*.log 2>/dev/null ||
      echo "(no such lines in ${out}/bench-${name})"
  done
fi
# the hyper-connection read: Turing copies the staged read's tiles synchronously, so the plain and split reads may beat it
want hc && for v in 1 2 3; do
  bench "hc-${v}" -t conv,prose -r "${LONG_REPS:-2}" -- "${engine[@]}" --exp "hc_read=${v}" --decode-timing
  grep -ho 'the hyper-connection read runs as [a-z]*' "${out}/bench-hc-${v}"/*.log 2>/dev/null | head -n 1
  grep -h 'basalt decode split' "${out}/bench-hc-${v}"/*.log 2>/dev/null | tail -n 2
done

echo
echo "=== summary (t/s; short = replies of at most 96 tokens; with -r above 1: mean +- deviation, the first run cold)"
printf '%s\n' "${summary[@]}"
echo "log: ${log}"
