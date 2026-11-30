#!/usr/bin/env bash
# CPU-часть: FRANQ (калибровка на dev, оценка на test) против наших сигналов и ансамблей,
# в двух постановках — все ответы и только содержательные (без отказов).
# Нужны (в architect_folder/): dump_final.jsonl, franq_features.jsonl и sidecar-файлы прогона C4.
set -euo pipefail
SIDECARS=(--sidecar semantic_clusters.jsonl --sidecar gpu_cards.jsonl --sidecar gpu_cards2.jsonl --sidecar ccp.jsonl
          --sidecar local_cards.jsonl --sidecar mech_cards.jsonl --sidecar franq_features.jsonl)
for f in dump_final.jsonl franq_features.jsonl semantic_clusters.jsonl gpu_cards.jsonl gpu_cards2.jsonl ccp.jsonl \
         local_cards.jsonl mech_cards.jsonl; do
    [[ -s "$f" ]] || { echo "нет $f"; exit 1; }
done
echo "=== $(date '+%F %T') FRANQ против наших: все ответы ==="
python -m screener.run_screener --input dump_final.jsonl "${SIDECARS[@]}" --franq --cache-dir screener_cache \
    > franq_compare_all.txt 2>&1
echo "=== $(date '+%F %T') FRANQ против наших: без отказов ==="
python -m screener.run_screener --input dump_final.jsonl "${SIDECARS[@]}" --franq --exclude-refusals \
    --cache-dir screener_cache > franq_compare_answered.txt 2>&1
echo "Готово: franq_compare_all.txt, franq_compare_answered.txt"
