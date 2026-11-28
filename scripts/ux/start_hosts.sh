#!/bin/sh
# Start one emulation host per persona and scenario:
#     sh scripts/ux/start_hosts.sh name fixture [name fixture ...]
# Each host gets the folder $UX_RUNS/<name> (default: ux_runs/ in the
# repository) and logs to <name>.log beside it. Waits until all are ready.
cd "$(dirname "$0")/../.." || exit 1
RUNS=${UX_RUNS:-$(pwd)/ux_runs}
CACHE=${CIRCUITINSIGHT_CACHE_DIR:-$RUNS/cache}
PY=${PYTHON:-./.venv/python.exe}
mkdir -p "$RUNS"
while [ $# -ge 2 ]; do
  name=$1; fix=$2; shift 2
  R=$RUNS/$name
  rm -rf "$R"; mkdir -p "$R"
  (PYTHONIOENCODING=utf-8 PYTHONPATH=src MKL_THREADING_LAYER=SEQUENTIAL \
   CIRCUITINSIGHT_CACHE_DIR=$CACHE XDG_CACHE_HOME=$CACHE \
   nohup "$PY" scripts/ux/host.py "$R" "$fix" > "$R.log" 2>&1 &)
done
sleep 2
for i in $(seq 1 180); do
  all=1
  for R in "$RUNS"/*/; do
    [ "$(basename "$R")" = cache ] && continue
    [ -f "$R/ready" ] || all=0
  done
  [ $all = 1 ] && break
  sleep 1
done
ls -d "$RUNS"/*/ready 2>/dev/null | wc -l
