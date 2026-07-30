"""Progressive binarization QAT for Qwen3 -> Q1_0_g128 (1 sign bit + one FP16 scale / 128).

Deployment quantizer (the thing we are training *toward*):

    group g = 128 consecutive weights along the INPUT dim of a row
    s_g     = mean(|w|) over the group                       (one FP16 number)
    w_q     = s_g * sign(w)                                  (one bit per weight)

symmetric, no zero point  =>  1 + 16/128 = **1.125 bits per weight**, end to end.

Progressive schedule (BinaryLLM, arXiv:2508.06974). Instead of snapping the pretrained
weights onto that quantizer in one step, the sign function is replaced by a smooth
surrogate that anneals into it:

    F(x, t) = tanh(t*x) / tanh(t)          x = w / s_g
    t(c)    = 1.3 * exp(0.22*c) - 1.3      c = 0 .. N_PHASES-1

    t(0)  = 0        =>  F(x,0) = x        => w_q = s_g * (w/s_g) = w  EXACTLY.
    t->oo            =>  F(x,t) -> sign(x) => w_q = s_g * sign(w).

So **phase 0 IS the original model**, bit for bit, and the transition to 1 bit is a
continuous deformation of the weight map rather than a shock. `t(19) = 83.68` is close
to but not exactly sign, so phase index N_PHASES is a final HARD phase: the forward is
the true deployment quantizer, the backward keeps the phase-19 surrogate derivative.

The surrogate is used **consistently in forward and backward** -- there is no detached
straight-through box estimator anywhere below phase N_PHASES. `_ProgressiveBinarize`
recomputes tanh in its backward instead of saving it, so nothing weight-sized is
retained on the autograd tape (that matters: the tied embedding alone is 311M weights).
The group scale s_g is treated as a constant w.r.t. w (ds/dw = 0); at t = 0 the
s-dependence cancels algebraically, so the identity property holds in the gradient too.

Scales, and why they are free
-----------------------------
Two learnable scales per binarized matrix, both mergeable at inference, both costing
ZERO extra stored bits:

  * `row_scale` [out, 1] -- folds into that row's FP16 group scales (s_g *= row_scale).
  * `in_scale`  [in]     -- scales the *input* activation, so it folds into whatever
    produced that activation. Consumers that share an input must share the parameter,
    otherwise it is not mergeable. Per Qwen3 decoder layer:

        input_layernorm  ->  q_proj, k_proj, v_proj   (shared)   folds into norm weight
        post_attn_norm   ->  gate_proj, up_proj       (shared)   folds into norm weight
        attn output      ->  o_proj                              folds into v_proj rows
        silu(gate)*up    ->  down_proj                           folds into up_proj rows

    (`a * (attn @ V) = attn @ (V * a)` and `a * (silu(g)*u) = silu(g) * (a*u)`.)

  The tied embedding / LM head share one latent weight AND one row_scale, and carry no
  in_scale, so the tied pair dequantizes to literally the same matrix.

Interface mirrors `ternary_qat.py` so it drops into `full_train_progressive.py`:
    convert_to_progressive_binary / freeze_non_binary / set_progressive_phase
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

G = 128                  # group size along the input / hidden dim
SCALE_BITS = 16          # one FP16 scale per group
N_PHASES = 20            # smooth phases c = 0..19; c = N_PHASES is the hard phase
T_A, T_B = 1.3, 0.22     # t(c) = T_A*exp(T_B*c) - T_A
T_EPS = 1e-4             # below this t, F(x,t) is the identity to <2e-6 relative
EPS = 1e-8               # floor on a group scale (all-zero group)

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# where each in_scale folds at export time (Stage D). "norm" = the layer's own
# preceding RMSNorm weight; otherwise the row_scale of the named projection.
INPUT_SCALE_MERGE_TARGET = {
    "q_proj": "input_layernorm", "k_proj": "input_layernorm", "v_proj": "input_layernorm",
    "gate_proj": "post_attention_layernorm", "up_proj": "post_attention_layernorm",
    "o_proj": "v_proj", "down_proj": "up_proj",
}


def phase_temperature(c, n_phases=N_PHASES):
    """t(c); the hard phase (c >= n_phases) reports the last smooth temperature."""
    c = min(float(c), float(n_phases - 1))
    return T_A * math.exp(T_B * c) - T_A


def binary_bpp(group_size=G, scale_bits=SCALE_BITS):
    """Q1_0_g128 bits per weight. Symmetric, so no zero point term: 1 + 16/128 = 1.125."""
    return 1.0 + scale_bits / group_size


def _grouped(w, group=G):
    """View [R, C] as [R, C//group, group]. Requires C % group == 0."""
    r, c = w.shape
    return w.view(r, c // group, group)


def _group_scale(wg, eps=EPS):
    """absmean scale per (row, group): [R, C//group, 1]."""
    return wg.abs().mean(-1, keepdim=True).clamp_min(eps)


def _binarize(w, t, hard, group=G, eps=EPS):
    """s * F(w/s, t), or s * sign(w) when hard. Pure forward, no autograd bookkeeping."""
    if t <= T_EPS and not hard:
        return w
    wg = _grouped(w, group)
    s = _group_scale(wg, eps)
    if hard:
        q = torch.sign(wg) + (wg == 0).to(wg.dtype)      # sign(0) := +1, keeps {-1,+1}
    else:
        q = torch.tanh(t * (wg / s)) / math.tanh(t)
    return (s * q).view_as(w)


class _ProgressiveBinarize(torch.autograd.Function):
    """y = s * F(w/s, t) with s = absmean(group) held constant w.r.t. w.

    backward:  dy/dw = t * (1 - tanh^2(t*w/s)) / tanh(t)

    which is the exact derivative of the forward map, recomputed here rather than
    saved, so the tape holds only `w` (already resident as a parameter). At t = 0 both
    the value and the gradient are the identity. In the hard phase the forward is the
    deployment quantizer and the backward keeps the phase-19 surrogate -- a straight
    -through estimator whose surrogate is the last smooth phase, not a box function.
    """

    @staticmethod
    def forward(ctx, w, t, hard, group, eps):
        ctx.t, ctx.hard, ctx.group, ctx.eps = float(t), bool(hard), int(group), float(eps)
        ctx.save_for_backward(w)
        return _binarize(w, ctx.t, ctx.hard, ctx.group, ctx.eps)

    @staticmethod
    def backward(ctx, gy):
        (w,) = ctx.saved_tensors
        t = ctx.t
        if t <= T_EPS and not ctx.hard:
            return gy, None, None, None, None
        wg = _grouped(w, ctx.group)
        s = _group_scale(wg, ctx.eps)
        u = torch.tanh(t * (wg / s))
        d = (t / math.tanh(t)) * (1.0 - u * u)
        return (_grouped(gy, ctx.group) * d).view_as(w), None, None, None, None


class _BinaryBase(nn.Module):
    """Shared phase bookkeeping. `phase_c` is a plain float, deliberately not a buffer:
    the trainer recomputes it from the token counter every step, so persisting a stale
    copy in the checkpoint would only create a way for the two to disagree."""

    def __init__(self, group=G, n_phases=N_PHASES):
        super().__init__()
        self.group = int(group)
        self.n_phases = int(n_phases)
        self.phase_c = 0.0

    def set_phase(self, c):
        self.phase_c = float(max(0.0, min(float(self.n_phases), float(c))))

    @property
    def is_hard(self):
        return self.phase_c >= self.n_phases

    @property
    def temperature(self):
        return phase_temperature(self.phase_c, self.n_phases)

    def _quantize(self, w):
        return _ProgressiveBinarize.apply(w, self.temperature, self.is_hard, self.group, EPS)


class BinaryLinear(_BinaryBase):
    """Drop-in for nn.Linear with a latent FP weight binarized on every forward.

    `shared_from` makes this module reuse another binary module's latent weight AND
    row_scale (used for the tied LM head, so the tie survives training and export).
    """

    def __init__(self, lin: nn.Linear, in_scale=None, latent_dtype=torch.float32,
                 group=G, n_phases=N_PHASES, shared_from=None):
        super().__init__(group=group, n_phases=n_phases)
        self.in_features, self.out_features = lin.in_features, lin.out_features
        if self.in_features % self.group:
            raise ValueError(f"in_features {self.in_features} not divisible by group {self.group}")
        if shared_from is not None:
            self.weight = shared_from.weight
            self.row_scale = shared_from.row_scale
            self.shared = True
        else:
            self.weight = nn.Parameter(lin.weight.detach().clone().to(latent_dtype))
            self.row_scale = nn.Parameter(torch.ones(self.out_features, 1, dtype=latent_dtype,
                                                     device=lin.weight.device))
            self.shared = False
        # assignment (not register_parameter) so a SHARED Parameter object is registered
        # here as well as on its other consumers; nn.Module dedupes it in .parameters().
        self.in_scale = in_scale            # nn.Parameter, possibly shared, or None
        self.bias = None
        if lin.bias is not None:
            self.bias = nn.Parameter(lin.bias.detach().clone().to(latent_dtype))

    def effective_weight(self):
        return self.row_scale * self._quantize(self.weight)

    def forward(self, x):
        if self.in_scale is not None:
            x = x * self.in_scale.to(x.dtype)
        w = self.effective_weight().to(x.dtype)
        return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, group={self.group}, "
                f"phase={self.phase_c:g}, in_scale={self.in_scale is not None}, shared={self.shared}")


class BinaryEmbedding(_BinaryBase):
    """Drop-in for nn.Embedding. Only the looked-up rows are binarized -- the group
    scale is per (row, group), so quantizing the gathered rows is identical to
    quantizing the full table and then gathering, at 1/1000th the cost."""

    def __init__(self, emb: nn.Embedding, latent_dtype=torch.float32, group=G, n_phases=N_PHASES):
        super().__init__(group=group, n_phases=n_phases)
        self.num_embeddings, self.embedding_dim = emb.num_embeddings, emb.embedding_dim
        if self.embedding_dim % self.group:
            raise ValueError(f"embedding_dim {self.embedding_dim} not divisible by group {self.group}")
        self.padding_idx = emb.padding_idx
        self.out_dtype = emb.weight.dtype        # latents are FP32; the graph stays BF16
        self.weight = nn.Parameter(emb.weight.detach().clone().to(latent_dtype))
        self.row_scale = nn.Parameter(torch.ones(self.num_embeddings, 1, dtype=latent_dtype,
                                                 device=emb.weight.device))

    def forward(self, ids):
        flat = ids.reshape(-1)
        rows = self.weight[flat]                                  # [n, H]
        out = self.row_scale[flat] * self._quantize(rows)
        if self.padding_idx is not None:
            out = out * (flat != self.padding_idx).to(out.dtype).unsqueeze(-1)
        return out.view(*ids.shape, self.embedding_dim).to(self.out_dtype)

    def extra_repr(self):
        return (f"vocab={self.num_embeddings}, dim={self.embedding_dim}, "
                f"group={self.group}, phase={self.phase_c:g}")


# --------------------------------------------------------------------------------------
# conversion
# --------------------------------------------------------------------------------------

def _new_in_scale(n, dtype, device):
    return nn.Parameter(torch.ones(n, dtype=dtype, device=device))


def convert_to_progressive_binary(model, include_embeddings=True, in_scale=True,
                                  latent_dtype=torch.float32, group=G, n_phases=N_PHASES,
                                  only_layers=None, verbose=True):
    """Replace attention/MLP linears (and, by default, the tied embedding + LM head)
    with progressive binary QAT modules. Returns the model, converted in place.

    in_scale parameters are SHARED between consumers of the same activation so they
    stay mergeable at export -- see INPUT_SCALE_MERGE_TARGET.

    `only_layers` restricts conversion to those decoder-layer indices, leaving the rest
    in BF16. That is a diagnostic / curriculum knob (the Phase 3 sensitivity ranking
    orders which layers should be sharpened first), not a deployable configuration.
    """
    n_lin, n_emb, tied = 0, 0, False

    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        raise ValueError("could not find model.model.layers; unsupported architecture")

    for li, layer in enumerate(layers):
        if only_layers is not None and li not in only_layers:
            continue
        attn, mlp = layer.self_attn, layer.mlp
        # per-layer device, not a global one: under a pipeline split different layers live
        # on different GPUs and the in_scale must follow its own layer
        def _isc(lin):
            return _new_in_scale(lin.in_features, latent_dtype, lin.weight.device) if in_scale else None
        attn_in, mlp_in = _isc(attn.q_proj), _isc(mlp.gate_proj)
        o_in, down_in = _isc(attn.o_proj), _isc(mlp.down_proj)
        for parent, name, isc in ((attn, "q_proj", attn_in), (attn, "k_proj", attn_in),
                                  (attn, "v_proj", attn_in), (attn, "o_proj", o_in),
                                  (mlp, "gate_proj", mlp_in), (mlp, "up_proj", mlp_in),
                                  (mlp, "down_proj", down_in)):
            child = getattr(parent, name)
            new = BinaryLinear(child, in_scale=isc, latent_dtype=latent_dtype,
                               group=group, n_phases=n_phases)
            # remember who owns each shared in_scale, by PATH (a module reference would be
            # registered as a submodule and duplicated all over state_dict)
            owner = {"k_proj": "q_proj", "v_proj": "q_proj", "up_proj": "gate_proj"}.get(name)
            if owner is not None and in_scale:
                sub = "self_attn" if parent is attn else "mlp"
                new._share_in_scale_src = f"model.layers.{li}.{sub}.{owner}"
            setattr(parent, name, new)
            n_lin += 1

    if include_embeddings:
        emb = model.get_input_embeddings()
        head = model.get_output_embeddings()
        tied = head is not None and head.weight.data_ptr() == emb.weight.data_ptr()
        bemb = BinaryEmbedding(emb, latent_dtype=latent_dtype, group=group, n_phases=n_phases)
        model.set_input_embeddings(bemb)
        n_emb += 1
        if head is not None:
            bhead = BinaryLinear(head, in_scale=None, latent_dtype=latent_dtype, group=group,
                                 n_phases=n_phases, shared_from=bemb if tied else None)
            if tied:
                bhead._share_weight_src = "model.embed_tokens"
            if hasattr(model, "set_output_embeddings"):
                model.set_output_embeddings(bhead)
            else:
                model.lm_head = bhead
            n_emb += 1

    if verbose:
        print(f"[binary_qat] converted {n_lin} linears"
              + (f" + {n_emb} embedding/head modules (tied={tied})" if include_embeddings else "")
              + f" | group {group} | {n_phases} smooth phases + 1 hard | "
                f"{binary_bpp(group):.3f} bpw target", flush=True)
    return model


def retie_shared(model, verbose=False):
    """Re-establish shared-Parameter identity, and report how much had drifted.

    `nn.Module._apply` (behind `.to()`, `.cuda()`, `.half()`) can hand each module a NEW
    Parameter object, which silently splits a shared tensor into independent copies --
    the tied LM head would then drift away from the embedding and the in_scales would
    stop being mergeable. Converting after the device move avoids it; this makes the
    invariant checkable and repairable either way.
    """
    fixed = 0
    for m in model.modules():
        src = getattr(m, "_share_weight_src", None)
        if src is not None:
            o = model.get_submodule(src)
            if m.weight is not o.weight or m.row_scale is not o.row_scale:
                m.weight, m.row_scale = o.weight, o.row_scale
                fixed += 1
        src = getattr(m, "_share_in_scale_src", None)
        if src is not None:
            o = model.get_submodule(src)
            if m.in_scale is not o.in_scale:
                m.in_scale = o.in_scale
                fixed += 1
    if verbose or fixed:
        print(f"[binary_qat] retie_shared: repaired {fixed} broken share(s)", flush=True)
    return fixed


def set_progressive_phase(model, c):
    """Set the schedule position on every binary module. c in [0, N_PHASES]; c == N_PHASES
    is the hard deployment quantizer. Fractional c is allowed (continuous ramp)."""
    n = 0
    for m in model.modules():
        if isinstance(m, _BinaryBase):
            m.set_phase(c)
            n += 1
    return n


def phase_from_progress(progress, n_phases=N_PHASES, hard_frac=0.15):
    """Map a 0..1 training-progress fraction onto the phase index.

    The ramp finishes at progress = 1 - hard_frac, so the last `hard_frac` of the run
    trains at the HARD quantizer. That tail is not optional: the exported model is the
    hard one, and phase 19 still sits ~5% (relative Frobenius) away from it.
    """
    p = min(max(float(progress), 0.0), 1.0)
    ramp = max(1.0 - float(hard_frac), 1e-9)
    return min(p / ramp, 1.0) * float(n_phases)


def freeze_non_binary(model, train_embeddings=True):
    """Everything trainable except, optionally, the binarized embedding/LM head latents.

    Unlike the ternary run, the default is to TRAIN the embedding: the 1.125 bpw target
    is end-to-end, so the tied 311M-parameter table is binarized too and needs to adapt.
    `train_embeddings=False` reproduces the old frozen-embedding arm for ablation.
    """
    trainable, frozen = 0, 0
    for name, p in model.named_parameters():
        is_embed = ("embed_tokens" in name or "lm_head" in name)
        want = train_embeddings or not is_embed
        p.requires_grad_(want)
        if want:
            trainable += p.numel()
        else:
            frozen += p.numel()
    print(f"[binary_qat] trainable {trainable/1e6:.1f}M params, frozen {frozen/1e6:.1f}M", flush=True)
    return model


def phase_from_progress_logt(progress, n_phases=N_PHASES, hard_frac=0.15, t_min=1e-3):
    """Geometric-in-temperature ramp. Returns a phase index, same as
    `phase_from_progress`, but paced so equal token spend covers equal RATIOS of t.

    Why not pace on the phase index: for small c, t(c) = 1.3(e^0.22c - 1) is very nearly
    LINEAR (t ~ 0.286c), while the damage is quadratic -- expanding the map gives

        F(x,t) = x + (t^2/3)*x*(1 - x^2) + O(t^4)

    so the perturbation grows like t^2 and, measured on this checkpoint, the untrained
    model is already destroyed by t ~ 0.15 (EAR 1.000 -> 0.351 between c=0 and c=0.5).
    A phase-linear ramp therefore crosses the entire survivable range in the first 2.5%
    of the schedule and spends the remaining 97.5% below water.

    Geometric spacing puts ~44% of the ramp below t = 0.15 instead of 2.5%. See
    reports/stage_c_pacing.md; the numbers come from run_binary_damage_curve.sh and
    run_binary_cliff.sh, not from a prior.
    """
    p = min(max(float(progress), 0.0), 1.0)
    ramp = max(1.0 - float(hard_frac), 1e-9)
    q = min(p / ramp, 1.0)
    if q >= 1.0:
        return float(n_phases)
    t_max = phase_temperature(n_phases - 1, n_phases)
    t = float(t_min) * (t_max / float(t_min)) ** q
    return math.log1p(t / T_A) / T_B


RAMPS = {"phase": phase_from_progress, "logt": phase_from_progress_logt}


def freeze_to_binary_only(model):
    """Train ONLY the parameters of binary modules. Used with a partial conversion
    (`only_layers`), where letting the untouched BF16 rest of the model train as well
    would confound the question being asked -- can the binarized layers recover?
    """
    keep = set()
    for m in model.modules():
        if isinstance(m, (BinaryLinear, BinaryEmbedding)):
            keep.update(id(p) for p in m.parameters(recurse=False))
    trainable = 0
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)
        if p.requires_grad:
            trainable += p.numel()
    print(f"[binary_qat] binary-only training: {trainable/1e6:.1f}M trainable params", flush=True)
    return model


def scale_init_mode(model, enable=True):
    """Binary-aware init: train ONLY the scales (row_scale / in_scale) with the pretrained
    weights frozen, for ~50 steps at the target temperature, before the schedule starts.
    The paper reports this beats AWQ/GPTQ preprocessing as a 1-bit starting point.

    Returns the number of parameters left trainable.
    """
    n = 0
    for name, p in model.named_parameters():
        is_scale = name.endswith("row_scale") or name.endswith("in_scale")
        p.requires_grad_(is_scale if enable else True)
        if p.requires_grad:
            n += p.numel()
    if enable:
        print(f"[binary_qat] scale-init mode ON: {n/1e3:.1f}K scale params trainable, "
              f"all latent weights frozen", flush=True)
    else:
        print(f"[binary_qat] scale-init mode OFF: {n/1e6:.1f}M params trainable", flush=True)
    return n


# --------------------------------------------------------------------------------------
# accounting, stats, export payload
# --------------------------------------------------------------------------------------

def binary_accounting(model, group=G, scale_bits=SCALE_BITS):
    """Bits-per-parameter accounting for the whole model at the hard quantizer.

    row_scale and in_scale are NOT counted: both merge into tensors that already exist
    (group scales / the preceding norm or projection rows), so they add no stored bits.
    Norms and biases stay FP16 and are counted at 16 bits.
    """
    binarized, keep16, n_groups = 0, 0, 0
    seen = set()
    for m in model.modules():
        if isinstance(m, (BinaryLinear, BinaryEmbedding)):
            if id(m.weight) in seen:      # tied pair counts once
                continue
            seen.add(id(m.weight))
            binarized += m.weight.numel()
            n_groups += m.weight.numel() // m.group
    # everything left over (norms, biases) stays FP16; scales merge into existing tensors
    for name, p in model.named_parameters():
        if name.endswith("row_scale") or name.endswith("in_scale") or id(p) in seen:
            continue
        keep16 += p.numel()
    total = binarized + keep16
    bits = binarized * 1 + n_groups * scale_bits + keep16 * 16
    return {
        "binarized_params": binarized,
        "fp16_params": keep16,
        "total_params": total,
        "n_groups": n_groups,
        "quantized_bpp": binary_bpp(group, scale_bits),
        "whole_model_bpp": bits / max(total, 1),
        "bytes": bits / 8.0,
    }


@torch.no_grad()
def binary_stats(model, max_modules=None):
    """Aggregate progress toward the hard quantizer. `dist_to_hard` is the relative
    Frobenius distance between the current effective weight map and the deployment
    quantizer: 1.0-ish at phase 0, 0.0 at the hard phase."""
    num, den, n, phase, t = 0.0, 0.0, 0, 0.0, 0.0
    rs, isc = [], []
    for m in model.modules():
        if not isinstance(m, (BinaryLinear, BinaryEmbedding)):
            continue
        if max_modules is not None and n >= max_modules:
            break
        phase, t = m.phase_c, m.temperature
        w = m.weight
        soft = _binarize(w, t, m.is_hard, m.group)
        hard = _binarize(w, t, True, m.group)
        num += float(((soft - hard) ** 2).sum())
        den += float((hard ** 2).sum())
        rs.append(float(m.row_scale.mean()))
        if getattr(m, "in_scale", None) is not None:
            isc.append(float(m.in_scale.mean()))
        n += 1
    return {
        "phase": phase, "t": t, "modules": n,
        "dist_to_hard": math.sqrt(num / max(den, 1e-12)),
        "row_scale_mean": sum(rs) / max(len(rs), 1),
        "in_scale_mean": sum(isc) / max(len(isc), 1) if isc else 1.0,
    }


@torch.no_grad()
def binary_payload(module):
    """The exact Q1_0_g128 content of one module, for the GGUF writer (Stage D).

    signs   int8  [out, in]            values in {-1, +1}
    scales  fp16  [out, in//group]     = row_scale * absmean(group)
    in_scale fp32 [in] or None         must be merged into this module's producer
                                       (see INPUT_SCALE_MERGE_TARGET) -- it is NOT
                                       representable inside the Q1_0 block.
    """
    w = module.weight
    wg = _grouped(w, module.group)
    s = _group_scale(wg).squeeze(-1)                                  # [out, in//group]
    signs = (torch.sign(wg) + (wg == 0).to(wg.dtype)).view_as(w)
    return {
        "signs": signs.to(torch.int8),
        "scales": (module.row_scale * s).to(torch.float16),
        "in_scale": None if getattr(module, "in_scale", None) is None
                    else module.in_scale.detach().float(),
        "group": module.group,
        "shape": tuple(w.shape),
    }


@torch.no_grad()
def dequantize_payload(payload):
    """Inverse of binary_payload (excluding in_scale, which lives outside the block)."""
    signs = payload["signs"].float()
    r, c = payload["shape"]
    g = payload["group"]
    return (signs.view(r, c // g, g) * payload["scales"].float().unsqueeze(-1)).view(r, c)


@torch.no_grad()
def bake_for_inference(model, dtype=torch.float16, hard=None):
    """Replace every binary module with a plain Linear/Embedding holding its effective
    weight, computed once. `hard=None` bakes each module AT ITS CURRENT PHASE; hard=True
    forces the deployment quantizer.

    This is numerically identical to the QAT path, not an approximation: the QAT forward
    already casts the effective weight to the activation dtype before the matmul, so
    baking at that dtype changes nothing (gate 2 measures exactly 0.000e+00). It is the
    cheap way to evaluate mid-run -- a baked BF16 copy is 3.4 GB instead of 6.9 GB of
    FP32 latents, and forward stops re-binarizing 1.7B weights every token.

    in_scale is kept as an explicit pre-scale rather than merged, so this stays a pure
    numerical equivalence; merging happens in the exporter, where it is verified against
    these outputs.
    """
    def eff(child):
        h = child.is_hard if hard is None else bool(hard)
        t = 0.0 if h else child.temperature
        return child.row_scale * _binarize(child.weight, t, h, child.group)

    n = 0
    for module in model.modules():
        for cname, child in list(module.named_children()):
            if isinstance(child, BinaryLinear):
                wq = eff(child).to(dtype)
                lin = nn.Linear(child.in_features, child.out_features,
                                bias=child.bias is not None).to(wq.device, dtype)
                lin.weight.data.copy_(wq)
                if child.bias is not None:
                    lin.bias.data.copy_(child.bias.to(dtype))
                if child.in_scale is None:
                    setattr(module, cname, lin)
                else:
                    setattr(module, cname, _PreScaledLinear(child.in_scale.detach().to(dtype), lin))
                n += 1
            elif isinstance(child, BinaryEmbedding):
                wq = eff(child).to(dtype)
                emb = nn.Embedding(child.num_embeddings, child.embedding_dim,
                                   padding_idx=child.padding_idx).to(wq.device, dtype)
                emb.weight.data.copy_(wq)
                setattr(module, cname, emb)
                n += 1
    print(f"[binary_qat] baked {n} binary modules to plain layers", flush=True)
    return model


class _PreScaledLinear(nn.Module):
    def __init__(self, in_scale, lin):
        super().__init__()
        self.register_buffer("in_scale", in_scale)
        self.lin = lin

    def forward(self, x):
        return self.lin(x * self.in_scale.to(x.dtype))
