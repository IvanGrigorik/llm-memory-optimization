#!/usr/bin/env bash
# One experiment at a time on one GPU. Usage: run_queue.sh <gpu>
# Jobs are lines "name|manifest|config" in runs/_queue/gpu<gpu>.txt; lines can be appended while it runs.
# A line "STOP" ends the queue. Finished job names go to runs/_queue/gpu<gpu>.done.
cd "$(dirname "$0")/.." || exit 1
source scripts/local_cuda_env.sh
gpu="$1"; queue="runs/_queue/gpu${gpu}.txt"; done_file="runs/_queue/gpu${gpu}.done"; log="runs/_queue/gpu${gpu}.log"
export CUDA_VISIBLE_DEVICES="$gpu"
touch "$queue" "$done_file"
while true; do
  next=""
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    name="${line%%|*}"
    if ! grep -qxF "$name" "$done_file"; then next="$line"; break; fi
  done < "$queue"
  if [ -z "$next" ]; then sleep 60; continue; fi
  if [ "$next" = "STOP" ]; then echo "$(date -u +%FT%TZ) queue stopped" >> "$log"; break; fi
  IFS='|' read -r name manifest config <<< "$next"
  out="runs/$(date -u +%Y%m%dT%H%M%SZ)_${name}"
  echo "$(date -u +%FT%TZ) start $name -> $out" >> "$log"
  for try in 1 2 3 4 5 6 7 8 9 10; do
    .venv/bin/memopt optimize --benchmark "$manifest" --config "$config" --output "$out" 2>&1 \
      | grep --line-buffered -v 'Provider List' > "${out}.log"
    status=${PIPESTATUS[0]}
    # A short test held the GPU lock at start: nothing ran yet, so wait and start again.
    if grep -q "Another memopt GPU job is running" "${out}.log" && [ ! -e "$out/internal/checkpoint.json" ]; then
      echo "$(date -u +%FT%TZ) $name: GPU lock busy, retry $try" >> "$log"; sleep 30; continue
    fi
    break
  done
  echo "$(date -u +%FT%TZ) end $name (exit $status)" >> "$log"
  echo "$name" >> "$done_file"
done
