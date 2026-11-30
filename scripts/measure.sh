#!/usr/bin/env bash
# The measurements of docs/results.md are made here. Each backend is run with each of its models,
# in the threaded and the sequential pipeline, three times, and the runs are summarised by
# vbb-results. No sudo is needed by the script itself: the chip's power is read by vbb from the log
# of powermetrics, which is started first, in another terminal, with sudo:
#
#   sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 100 -b 1 \
#     -o results/raw/powermetrics.txt
#   ./scripts/measure.sh
#
# The setups are run in turn, a round of all of them at a time, so that a slow change in the
# machine's state (its temperature, or work started in the background) is spread over all of them
# instead of being taken by one. Before each run, the machine is left to settle for a few seconds;
# vbb then waits for 7 s, over the last 5 of which the chip's idle power is measured, to be
# subtracted from its power during the run. The Mac is kept awake meanwhile, with caffeinate. The
# method, and what was found about it, are described in docs/results.md.
#
# The reports, vbb's output for each run and a description of the session are written to a new
# folder, results/raw/m8/<date>-<time>/ (results/raw/ is ignored by git), and the summary of the
# runs to summary.md in it.
#
# Options:
#   --rounds N        the runs of each setup (3)
#   --frames N        the frames timed in each run (600), after --warmup N (30)
#   --pipelines P     threaded, sequential or both (the default)
#   --only REGEX      only the setups whose "backend model" is matched by the extended regular
#                     expression REGEX, such as 'coreml-ane' or 'coreml-.* yolox_nano_nn'
#   --pause S         the seconds for which the machine is left to settle before each run (5)
#   --power-log FILE  the powermetrics log (results/raw/powermetrics.txt), which must be in the
#                     course of being written
#   --no-power-log    the chip's power isn't measured; vbb's own CPU energy still is
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VBB=build/release/apps/vbb
RESULTS=build/release/apps/vbb-results
VIDEO=samples/clip_1080p.mp4

# Each setup is a backend and the model in models/ that it's given.
SETUPS=(
  "ort-cpu yolox_nano.onnx"
  "ort-coreml-cpu yolox_nano.onnx"
  "ort-coreml-gpu yolox_nano.onnx"
  "ort-coreml-ane yolox_nano.onnx"
  "ort-coreml-all yolox_nano.onnx"
  "coreml-cpu yolox_nano_fp32.mlpackage"
  "coreml-gpu yolox_nano_fp32.mlpackage"
  "coreml-gpu yolox_nano_fp16.mlpackage"
  "coreml-ane yolox_nano_fp16.mlpackage"
  "coreml-all yolox_nano_fp16.mlpackage"
  "coreml-ane yolox_nano_fp16_ane.mlpackage"
  "coreml-all yolox_nano_fp16_ane.mlpackage"
  "coreml-cpu yolox_nano_nn.mlmodel"
  "coreml-gpu yolox_nano_nn.mlmodel"
  "coreml-ane yolox_nano_nn.mlmodel"
  "coreml-all yolox_nano_nn.mlmodel"
  "coreml-ane yolox_nano_nn_ane.mlmodel"
  "coreml-all yolox_nano_nn_ane.mlmodel"
  "mpsgraph yolox_nano.onnx"
  "mlx-gpu yolox_nano.onnx"
  "mlx-cpu yolox_nano.onnx"
)

ROUNDS=3
FRAMES=600
WARMUP=30
PIPELINES=(threaded sequential)
ONLY=""
PAUSE=5
POWER_LOG=results/raw/powermetrics.txt

fail() {
  echo "measure: $*" >&2
  exit 1
}

usage() {
  sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'
}

need_value() {
  [ $# -ge 2 ] && [ -n "$2" ] || fail "no value was given for $1"
}

whole_number() {
  [[ "$2" =~ ^[0-9]+$ ]] || fail "a whole number is required for $1, not '$2'"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --rounds) need_value "$@"; whole_number "$1" "$2"; ROUNDS=$2; shift 2 ;;
    --frames) need_value "$@"; whole_number "$1" "$2"; FRAMES=$2; shift 2 ;;
    --warmup) need_value "$@"; whole_number "$1" "$2"; WARMUP=$2; shift 2 ;;
    --pause) need_value "$@"; whole_number "$1" "$2"; PAUSE=$2; shift 2 ;;
    --only) need_value "$@"; ONLY=$2; shift 2 ;;
    --power-log) need_value "$@"; POWER_LOG=$2; shift 2 ;;
    --no-power-log) POWER_LOG=""; shift ;;
    --pipelines)
      need_value "$@"
      case "$2" in
        threaded | sequential) PIPELINES=("$2") ;;
        both) PIPELINES=(threaded sequential) ;;
        *) fail "--pipelines is threaded, sequential or both, not '$2'" ;;
      esac
      shift 2
      ;;
    -h | --help) usage; exit 0 ;;
    *) fail "unknown option '$1' (the options are listed by --help)" ;;
  esac
done
[ "$(uname)" = Darwin ] || fail "the measurements are made on macOS, where powermetrics is found"
[ "$ROUNDS" -ge 1 ] || fail "at least 1 round is required"
[ "$FRAMES" -ge 1 ] || fail "at least 1 frame is required"

[ -x "$VBB" ] && [ -x "$RESULTS" ] ||
  fail "vbb isn't built: cmake --preset release && cmake --build --preset release"
[ -f "$VIDEO" ] || fail "$VIDEO isn't there: ./scripts/get_samples.sh"

# The setups that are run: those that are picked by --only and whose model is there.
RUN=()
for setup in "${SETUPS[@]}"; do
  if [ -n "$ONLY" ] && ! [[ "$setup" =~ $ONLY ]]; then continue; fi
  model="${setup#* }"
  if [ ! -e "models/$model" ]; then
    echo "measure: '$setup' is left out: models/$model isn't there (it's made by" \
      "scripts/get_models.sh or scripts/export_coreml.py)" >&2
    continue
  fi
  RUN+=("$setup")
done
[ ${#RUN[@]} -gt 0 ] || fail "no setup is left to be run"

# powermetrics writes a sample every 100 ms, so a log that hasn't changed for some seconds isn't
# being written.
if [ -n "$POWER_LOG" ]; then
  [ -f "$POWER_LOG" ] || fail "$POWER_LOG isn't there. powermetrics is started first, in another" \
    "terminal (see the top of this script), or the chip's power is left out with --no-power-log"
  age=$(($(date +%s) - $(stat -f %m "$POWER_LOG")))
  [ "$age" -le 5 ] || fail "$POWER_LOG hasn't been written to for ${age} s: is powermetrics" \
    "running? (or the chip's power is left out with --no-power-log)"
fi

# The conditions of the measurement are checked, as far as they can be, and recorded.
if ! pmset -g ps | head -n 1 | grep -q "AC Power"; then
  echo "measure: the Mac is running on its battery; it's best plugged in" >&2
fi
if pmset -g | grep -Eq '^ *lowpowermode +1'; then
  echo "measure: Low Power Mode is on, by which the chip is slowed" >&2
fi

OUT="results/raw/m8/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
{
  echo "started:   $(date)"
  echo "machine:   $(sysctl -n machdep.cpu.brand_string), $(sysctl -n hw.memsize | awk '{ print $1 / 1073741824 " GB" }')"
  echo "macOS:     $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
  echo "commit:    $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- || echo ', with changes')"
  echo "settings:  $ROUNDS round(s) of ${#RUN[@]} setup(s), ${PIPELINES[*]}; $FRAMES frames after $WARMUP warm-up; ${PAUSE} s pause"
  echo "power log: ${POWER_LOG:-(none)}"
  echo "power:     $(pmset -g ps | head -n 1)"
  echo "low power: $(pmset -g | awk '/lowpowermode/ { print ($2 == 1 ? "on" : "off") }')"
  echo "thermal:   $(pmset -g therm | tr -s '\n' ' ')"
} >"$OUT/session.txt"

caffeinate -di -w $$ &

total=$((ROUNDS * ${#PIPELINES[@]} * ${#RUN[@]}))
echo "==> $total runs, into $OUT"
n=0
failed=0
started=$(date +%s)
for round in $(seq 1 "$ROUNDS"); do
  for pipeline in "${PIPELINES[@]}"; do
    index=0
    for setup in "${RUN[@]}"; do
      index=$((index + 1))
      n=$((n + 1))
      backend="${setup%% *}"
      model="${setup#* }"
      name="$(printf '%s-r%d-%02d-%s-%s' "$pipeline" "$round" "$index" "$backend" "${model%.*}")"
      args=(--video "$VIDEO" --model "models/$model" --backend "$backend" --loop
        --frames "$FRAMES" --warmup "$WARMUP" --json "$OUT/$name.json")
      if [ "$pipeline" = sequential ]; then args+=(--sequential); fi
      if [ -n "$POWER_LOG" ]; then args+=(--power-log "$POWER_LOG"); fi

      echo "==> [$n/$total] round $round, $pipeline: $backend, $model"
      sleep "$PAUSE"
      if "$VBB" "${args[@]}" >"$OUT/$name.txt" 2>&1; then
        # The throughput, the energy and any warning are shown.
        sed -n '/^speed:/p; /^vbb:/p; /^energy:/,/^json:/{/^json:/!p;}' "$OUT/$name.txt" |
          sed 's/^/    /'
      else
        failed=$((failed + 1))
        echo "measure: the run failed; its output is in $OUT/$name.txt" >&2
      fi
    done
  done
done
echo "ended:     $(date)" >>"$OUT/session.txt"
echo "thermal:   $(pmset -g therm | tr -s '\n' ' ')" >>"$OUT/session.txt"

minutes=$((($(date +%s) - started + 30) / 60))
echo "==> $n runs in $minutes min, of which $failed failed"
shopt -s nullglob
reports=("$OUT"/*.json)
[ ${#reports[@]} -gt 0 ] || fail "no report was written"
# With the log, the chip's energy is worked out again by vbb-results, from all of the log: its
# times are then known best, and nothing is missed that was written after a run ended.
summarise=("$RESULTS")
if [ -n "$POWER_LOG" ]; then summarise+=(--power-log "$POWER_LOG"); fi
"${summarise[@]}" "${reports[@]}" >"$OUT/summary.md"
echo "==> the summary of the runs: $OUT/summary.md"
echo "    (made again, such as after the log is complete, with:"
echo "     ${summarise[*]} $OUT/*.json)"
[ "$failed" -eq 0 ]
