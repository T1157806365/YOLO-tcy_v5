#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-}; id=${2:-}
if [[ ! "$id" =~ ^0[1-6]$ ]]; then
  echo 'Usage: bash jiegou_v2/run_experiment.sh {train|smoke|val} {01..06} [extra flags]' >&2; exit 2
fi
shift 2
shopt -s nullglob
files=(configs/experiments/jiegou_v2/"${id}"_*.yaml)
[[ ${#files[@]} -eq 1 ]] || { echo 'Configuration not uniquely found' >&2; exit 2; }
cfg=${files[0]}
readarray -t output < <(python - "$cfg" <<'PY'
import sys,yaml
with open(sys.argv[1]) as f:c=yaml.safe_load(f)
print(c['output']['project']);print(c['output']['name'])
PY
)
project=${output[0]}; name=${output[1]}
case "$mode" in
  train)
    mkdir -p logs pid
    if [[ -f pid/$name.pid ]] && kill -0 "$(cat "pid/$name.pid")" 2>/dev/null; then echo "Process already running: $name"; exit 1; fi
    nohup python -u -m jiegou_v2.train --cfg "$cfg" "$@" > "logs/$name.log" 2>&1 &
    echo $! > "pid/$name.pid"
    echo "Started PID $(cat "pid/$name.pid")"
    echo "tail -f logs/$name.log"
    ;;
  smoke)
    python -u -m jiegou_v2.train --cfg "$cfg" --device 0 --smoke "$@"
    ;;
  val)
    python -u -m jiegou_v2.val --cfg "$cfg" --weights "$project/$name/weights/best.pt" --split test --device 3 --batch 4 --workers 4 --warmup 3 --plots "$@"
    ;;
  *) echo 'Expected train, smoke or val' >&2; exit 2;;
esac
