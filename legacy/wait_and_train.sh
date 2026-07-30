#!/bin/bash
# Waits for the hidden-cache generation to finish, HARD-VERIFIES the fresh logit cache
# and hidden cache are mutually aligned (offsets == attention lengths, per example),
# and ONLY THEN launches the distillation supervisor. This is the gate that stops us
# from starting a multi-day run on a subtly-misaligned cache.
set -u
cd /home/green-gpu/bonsai-pilot
CLOG=cache_hidden_v5.log
LOGITS=teacher_cache_v5h.npz
HMETA=teacher_hidden_v5.meta.npz

echo "[wait_and_train $(date +%H:%M:%S)] waiting for cache DONE..."
while ! grep -q "cache DONE" "$CLOG" 2>/dev/null; do sleep 30; done
echo "[wait_and_train $(date +%H:%M:%S)] cache reports DONE; verifying files exist"
[ -f "$LOGITS" ] || { echo "MISSING $LOGITS -> abort"; exit 1; }
[ -f "$HMETA" ]  || { echo "MISSING $HMETA -> abort"; exit 1; }

echo "[wait_and_train $(date +%H:%M:%S)] verifying logit/hidden alignment..."
/usr/bin/python3 - <<'PY'
import numpy as np, sys
z = np.load("teacher_cache_v5h.npz")
att = z["att"].sum(1)
m = np.load("teacher_hidden_v5.meta.npz")
off = m["offsets"]; layers = m["layers"].tolist()
lens = np.diff(off)
if len(lens) != len(att):
    print(f"ALIGN FAIL: seq count {len(lens)} != {len(att)}"); sys.exit(2)
if not (lens == att).all():
    bad = int((lens != att).sum()); print(f"ALIGN FAIL: {bad} examples mismatch"); sys.exit(2)
# spot-check one layer memmap length
q = np.load(f"teacher_hidden_v5.L{layers[0]}.i8", mmap_mode="r")
if q.shape[0] != int(off[-1]):
    print(f"ALIGN FAIL: memmap rows {q.shape[0]} != offsets end {int(off[-1])}"); sys.exit(2)
print(f"ALIGN OK: {len(lens)} seqs, {int(off[-1]):,} token-rows, layers {layers}")
PY
if [ $? -ne 0 ]; then echo "[wait_and_train] ALIGNMENT CHECK FAILED -> NOT launching training"; exit 2; fi

echo "[wait_and_train $(date +%H:%M:%S)] alignment good -> launching run_distill.sh"
setsid bash ./run_distill.sh >> full_train.log 2>&1 &
echo "[wait_and_train $(date +%H:%M:%S)] run_distill.sh launched (detached)"
