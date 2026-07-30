#!/bin/bash
# Cache the new 235k corpus (logit-only, ~41GB, ~2h) then auto-launch the 12h v6 run.
set -u
cd /home/green-gpu/bonsai-pilot
export CUDA_VISIBLE_DEVICES=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/usr/bin/python3

echo "[chain $(date +%H:%M:%S)] caching 235k corpus logit-only -> teacher_cache_v6.npz"
$PY cache_teacher.py --corpus corpus_v5.jsonl --out teacher_cache_v6.npz \
    --max-len 576 --topk 50 --bs 16 --limit 235008 --dev cuda:0 > cache_v6.log 2>&1

if ! grep -q "cache DONE" cache_v6.log; then
  echo "[chain $(date +%H:%M:%S)] CACHING FAILED -> not launching training"; exit 1
fi
echo "[chain $(date +%H:%M:%S)] caching done -> launching 12h logit-only flat-LR training"
setsid bash run_train_v6.sh 43200 >/dev/null 2>&1 &
echo "[chain $(date +%H:%M:%S)] training launched"
