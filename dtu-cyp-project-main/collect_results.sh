#!/bin/bash
# Collect the small result files needed locally into export.tgz, in the layout of results/:
#   <task>/morgan_mlp/default_s<seed>/       config, history, validation, baseline and test metrics
#   <task>/morgan_rdkit_mlp/sweep/<name>_s<seed>/   history, validation metrics, overrides
#   data_summary.txt and data_manifest.json
# Checkpoints, predictions and logs are left out.
#
# Run from this folder after the Morgan-only runs have finished:
#   ./collect_results.sh
# Unpack on the laptop from the repo root:
#   tar xzf export.tgz -C results --strip-components=1
set -euo pipefail
OUT=export
rm -rf "$OUT" export.tgz
mkdir -p "$OUT"

python data_summary.py > "$OUT/data_summary.txt"
cp data/manifest.json "$OUT/data_manifest.json"

for task in regression classification; do
  for seed in 42 43 44; do
    src=runs/$task/morgan_mlp/default_s$seed
    [ -d "$src" ] || continue
    dst=$OUT/$task/morgan_mlp/default_s$seed
    mkdir -p "$dst"
    for f in config.json history.jsonl validation_metrics.json baseline_metrics.json test_metrics.json; do
      cp "$src/$f" "$dst/"
    done
  done
  for src in runs/$task/morgan_rdkit_mlp/tune_*; do
    name=$(basename "$src")
    name=${name#tune_}
    dst=$OUT/$task/morgan_rdkit_mlp/sweep/$name
    mkdir -p "$dst"
    cp "$src/history.jsonl" "$src/validation_metrics.json" "$src/.hydra/overrides.yaml" "$dst/"
  done
done

echo "files: $(find "$OUT" -type f | wc -l)"
tar czf export.tgz "$OUT"
ls -la export.tgz
