"""Shared plumbing: run directories, append-only logging, hashing, model loading.

Every expensive step writes JSONL rows, never overwrites an earlier artifact.
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import unicodedata

PROJECT = "/home/green-gpu/bonsai-pilot"
BASE_MODEL = os.path.join(PROJECT, "models", "qwen3-orig")
ARTIFACTS = os.path.join(PROJECT, "artifacts")

SUBDIRS = ("allocations", "models", "logs", "reports", "quant_meta")


# --------------------------------------------------------------------------- run dir

def new_run_dir(prefix="slq_bridge"):
    run = os.path.join(ARTIFACTS, f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}")
    return init_run_dir(run)


def init_run_dir(run):
    os.makedirs(run, exist_ok=True)
    for d in SUBDIRS:
        os.makedirs(os.path.join(run, d), exist_ok=True)
    return run


def latest_run_dir(prefix="slq_bridge"):
    if not os.path.isdir(ARTIFACTS):
        return None
    runs = sorted(d for d in os.listdir(ARTIFACTS) if d.startswith(prefix))
    return os.path.join(ARTIFACTS, runs[-1]) if runs else None


def resolve_run(run=None):
    """--run may be omitted; then use the newest run directory."""
    if run:
        return init_run_dir(run)
    r = latest_run_dir()
    if r is None:
        raise SystemExit("no run directory found; create one with make_splits --out ...")
    return r


# --------------------------------------------------------------------------- logging

def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row, sort_keys=True, default=_jsonable) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def write_report(run, name, obj):
    """Write reports/<name>, preserving any previous version instead of clobbering it."""
    path = os.path.join(run, "reports", name)
    if os.path.exists(path):
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(os.path.getmtime(path)))
        base, ext = os.path.splitext(path)
        os.rename(path, f"{base}.superseded_{stamp}{ext}")
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    return path


def event(run, phase, msg, **kw):
    """Heartbeat/progress row. Also echoed to stdout so tail -f works."""
    row = {"ts": time.time(), "iso": time.strftime("%Y-%m-%dT%H:%M:%S"), "phase": phase, "msg": msg}
    row.update(kw)
    append_jsonl(os.path.join(run, "events.jsonl"), row)
    extra = " ".join(f"{k}={v}" for k, v in kw.items())
    print(f"[{row['iso']}][{phase}] {msg} {extra}", flush=True)
    return row


# --------------------------------------------------------------------------- hashing

def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def normalize_text(s):
    """Normalization used for every prompt hash and contamination check."""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace(" ", " ")
    s = " ".join(s.split())
    return s.strip().lower()


def text_hash(s):
    return hashlib.sha256(normalize_text(s).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- environment

def git_commit(path=PROJECT):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def env_info():
    import torch
    import transformers
    import numpy
    import scipy
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "cudnn": torch.backends.cudnn.version(),
        "git_commit": git_commit(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
        info["gpu_total_mb"] = torch.cuda.get_device_properties(0).total_memory // (1 << 20)
        try:
            info["driver"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
            ).decode().strip().splitlines()[0]
        except Exception:
            info["driver"] = "unknown"
    return info


def peak_vram_mb():
    import torch
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.max_memory_allocated() // (1 << 20))


# --------------------------------------------------------------------------- model

def load_model(path=BASE_MODEL, device="cuda", dtype=None, seed=None):
    """Load the base checkpoint. Deterministic eval settings, no grad."""
    import torch
    from transformers import AutoModelForCausalLM
    if seed is not None:
        set_seed(seed)
    dtype = dtype or torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True,
    )
    model.eval().to(device)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_tokenizer(path=BASE_MODEL):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def set_seed(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def transformer_linears(model):
    """The quantizable set: every nn.Linear inside the decoder blocks.

    Excludes lm_head/embedding (tied, handled separately), norms and biases.
    Returns {name: module} in model order.
    """
    import torch.nn as nn
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".layers." in name:
            out[name] = mod
    return out


ALLOC_GROUPS = (
    ("attn_qkv", ("q_proj", "k_proj", "v_proj")),
    ("attn_o", ("o_proj",)),
    ("mlp_gate_up", ("gate_proj", "up_proj")),
    ("mlp_down", ("down_proj",)),
)


def group_of(name):
    """Map a linear name to its (layer_index, allocation group) pair."""
    layer = int(name.split(".layers.")[1].split(".")[0])
    leaf = name.split(".")[-1]
    for gname, leaves in ALLOC_GROUPS:
        if leaf in leaves:
            return layer, gname
    raise KeyError(name)
