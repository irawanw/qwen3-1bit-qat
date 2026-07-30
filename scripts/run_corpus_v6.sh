#!/usr/bin/env bash
# Corpus v6 generation, both halves, on one GPU.
#   1. open-ended science/academic/general (real content, no MCQ template)
#   2. teacher-authored MCQs, over-generated ~1.6x so reformat_mcq.py --balance can keep
#      an equal number per answer letter (the teacher's own letter distribution is skewed)
# Everything is contamination-audited AFTER generation: a teacher writing about
# photosynthesis can coincidentally reproduce an ARC test item.
set -u
cd /home/green-gpu/bonsai-pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=3
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "PASS 1/2: open-ended (22,581 prompts)"
python3 data/teacher_selfdistill.py --prompts prompts_v6_open_remaining.jsonl \
  --out corpus_v6.jsonl --progress selfdistill_v6_open_progress.txt \
  --bs 96 --max-new 320 --budget-sec 14400 >> logs/selfdistill_v6.log 2>&1
say "  corpus_v6.jsonl now $(wc -l < corpus_v6.jsonl) records"

say "PASS 2/2: MCQ authoring (20,000 prompts)"
python3 data/teacher_selfdistill.py --prompts prompts_v6_mcq.jsonl \
  --out corpus_v6_mcq_raw.jsonl --progress selfdistill_v6_mcq_progress.txt \
  --bs 96 --max-new 400 --budget-sec 14400 >> logs/selfdistill_v6_mcq.log 2>&1
say "  raw MCQ $(wc -l < corpus_v6_mcq_raw.jsonl) records"

say "reformat + balance"
python3 data/reformat_mcq.py --raw corpus_v6_mcq_raw.jsonl --out corpus_v6_mcq.jsonl --balance

say "contamination audit of the GENERATED text (both halves)"
python3 -m slq_bridge.audit_prompts --run artifacts/slq_bridge_20260726_094500 \
    --prompts corpus_v6.jsonl --field text --write-clean
python3 -m slq_bridge.audit_prompts --run artifacts/slq_bridge_20260726_094500 \
    --prompts corpus_v6_mcq.jsonl --field text --write-clean
say "CORPUS V6 COMPLETE"
