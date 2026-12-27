#!/usr/bin/env bash
# Times Qwen4 on a Turing card under the settings the speed work compares, into one log (docs/turing.md, "Speed"):
#   oneshot  a 96-token one-shot start, three ways: the adaptive swaps as the link allows (the default), at the full
#            count of 96 a round (the default before), and with the swaps off
#   short    the server path's replies cut at 96 tokens (basalt-bench --max-reply 96), the same three ways
#   long     the server path's full fixtures: the default, the swaps off, and --max-context 32768
#   swaps    the full fixtures with at most 4, 8, 16 and 24 adaptive swaps a round (8 is the default on a 2.9 GB/s link)
#   stages   a server run with --decode-timing (whom the verify waited on) and one with --profile (the GPU stages)
#   hc       the hyper-connection read's two routes (the same bits a token): first BUILD_DIR's hc_fp8_mix_ref_parity
#            (the routes compared bit for bit, then us per read and per router launch at windows of 1..8 tokens), then
#            the engine with the encoded route (the default) and with the stream route for windows of up to 2 and 4
#            tokens (--exp hc_stream=2|4): the GPU stages' ms a window (--profile) and the fixtures' rates, in the
#            order 0, 4, 2, 0 so a drift shows
#
#   tools/turing_speed.sh MODEL.basalt
#
# Environment: MAX_CONTEXT=N (default 65536, what tools/check_turing.sh picks for 11 GB), REPS=N (the short replies'
# repetitions, default 3), LONG_REPS=N (the full fixtures', default 2), ONLY=LIST (some of oneshot,short,long,swaps,stages,hc;
# default all, about 40 minutes; ONLY=hc about 15), OUT=DIR (default turing-speed-DATE), BUILD_DIR=DIR (the test
# programs' build, default build75).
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
# the hyper-connection read: the encoded route's four kernels against the stream route's two, which a 64 KB card
# takes only when asked (--exp hc_stream=N)
if want hc; then
  echo
  echo "=== hc kernels ($(date +%T))"
  parity="${BUILD_DIR:-build75}/hc_fp8_mix_ref_parity"
  if [[ -x "${parity}" ]]; then
    "${parity}" --bench --reps 31 >"${out}/hc-kernels.txt" 2>&1
    echo "exit $?"
    grep -E 'stream vs encoded|^chain T|hc_fp8_mix_ref_parity:|^FAIL' "${out}/hc-kernels.txt" | head -n 40
    sed -n '/^bench:/,$p' "${out}/hc-kernels.txt"
  else
    echo "(no ${parity}: build it with cmake --build ${BUILD_DIR:-build75} --target hc_fp8_mix_ref_parity)"
  fi
  for v in 0 4 2 0; do
    n=$(( ${n:-0} + 1 ))
    bench "hc-${v}-${n}" -t conv,struct -- "${engine[@]}" --exp "hc_stream=${v}" --profile --decode-timing
    grep -ho 'the hyper-connection read takes its stream route[^(]*' "${out}/bench-hc-${v}-${n}"/*.log 2>/dev/null |
      head -n 1
    # a request's reply windows (not its first, solo window): its width, the read's two stages, the GPU total
    lines='basalt decode (timing: [0-9]+ windows, slot|split|GPU stages)'
    parts='(GDN|QSA) layers:|hc-read0 [0-9.]+|hc-read1\+router [0-9.]+|total [0-9.]+ ms/window'
    grep -hE "${lines}" "${out}/bench-hc-${v}-${n}"/*.log 2>/dev/null | grep -v ' 1 windows' |
      while IFS= read -r row; do
        case "${row}" in
          *'GPU stages'*) echo "  stages: $(grep -oE "${parts}" <<<"${row}" | paste -sd' ')" ;;
          *timing*) echo "  $(grep -oE '[0-9]+ windows, slot 0, avg T [0-9.]+' <<<"${row}")" ;;
          *) echo "  ${row#basalt decode }" ;;
        esac
      done
    bench "hc-${v}-${n}-rate" -t conv,struct,prose -r "${REPS:-3}" -- "${engine[@]}" --exp "hc_stream=${v}"
  done
fi
echo
echo "=== summary (t/s; short = replies of at most 96 tokens; with -r above 1: mean +- deviation, the first run cold)"
printf '%s\n' "${summary[@]}"
echo "log: ${log}"
