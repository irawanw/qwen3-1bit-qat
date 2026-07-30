"""Low-bit QAT modules for the Qwen3 Bonsai pilot.

This file intentionally separates three regimes:
  * q3.3 bridge: group-wise asymmetric 3-bit affine dequantization
  * q1 binary: Bonsai-style sign bit + FP16 scale per group of 128
  * progressive bridge->binary QAT: starts from the 3-bit bridge and anneals to q1
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

G = 128


def _groups(w, group=G):
    out_f, in_f = w.shape
    if in_f % group != 0:
        return None
    return w.view(out_f, in_f // group, group)


def affine_3bit(w, group=G):
    """Group-wise asymmetric 3-bit RTN.

    Uses 8 levels with per-group min/max. Metadata is two FP16-ish values per
    group in deployment, so effective raw storage is 3 + 32/128 = 3.25 b/w,
    close to the user's 3.3-bit bridge target.
    """
    wg = _groups(w, group)
    if wg is None:
        mn = w.amin(dim=-1, keepdim=True)
        mx = w.amax(dim=-1, keepdim=True)
        scale = ((mx - mn) / 7.0).clamp_min(1e-8)
        q = torch.round((w - mn) / scale).clamp(0, 7)
        return q * scale + mn
    mn = wg.amin(dim=-1, keepdim=True)
    mx = wg.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / 7.0).clamp_min(1e-8)
    q = torch.round((wg - mn) / scale).clamp(0, 7)
    return (q * scale + mn).view_as(w)


def symmetric_nbit(w, bits, group=G):
    """Group-wise signed symmetric n-bit RTN.

    bits=3 uses levels {-3..3}; bits=4 uses {-7..7}. This scale-only
    convention is intentionally compatible with the Q1 scale-only endpoint.
    """
    qmax = (1 << (bits - 1)) - 1
    wg = _groups(w, group)
    if wg is None:
        scale = (w.abs().amax(dim=-1, keepdim=True) / float(qmax)).clamp_min(1e-8)
        q = torch.round(w / scale).clamp(-qmax, qmax)
        return q * scale
    scale = (wg.abs().amax(dim=-1, keepdim=True) / float(qmax)).clamp_min(1e-8)
    q = torch.round(wg / scale).clamp(-qmax, qmax)
    return (q * scale).view_as(w)


def symmetric_3bit(w, group=G):
    return symmetric_nbit(w, 3, group)


@torch.no_grad()
def weighted_symmetric_nbit(w, h, bits, group=G, shrink_grid=None):
    """Activation-weighted signed n-bit quantization.

    h is a per-input-channel second moment. For every output row and group of
    128 input channels, choose a clipping shrink factor that minimizes
    sum_j h_j * (w_j - q_j)^2. This is a small diagonal-Hessian GPTQ/AWQ-style
    bridge, not full GPTQ.
    """
    if shrink_grid is None:
        shrink_grid = (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5)
    if w.shape[-1] % group != 0:
        return symmetric_nbit(w, bits, group)

    qmax = (1 << (bits - 1)) - 1
    out_f, in_f = w.shape
    wg = w.float().view(out_f, in_f // group, group)
    hg = h.float().clamp_min(1e-8).view(1, in_f // group, group)
    maxabs = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)

    best_err = None
    best_q = None
    for shrink in shrink_grid:
        scale = (maxabs * float(shrink) / float(qmax)).clamp_min(1e-8)
        q = torch.round(wg / scale).clamp(-qmax, qmax)
        deq = q * scale
        err = ((deq - wg).pow(2) * hg).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err = err
            best_q = deq
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_q = torch.where(take, deq, best_q)
    return best_q.view_as(w)


def weighted_symmetric_3bit(w, h, group=G, shrink_grid=None):
    return weighted_symmetric_nbit(w, h, 3, group, shrink_grid)


@torch.no_grad()
def choose_symmetric_nbit_shrink(w, h, bits, group=G, shrink_grid=None):
    if shrink_grid is None:
        shrink_grid = (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5)
    if w.shape[-1] % group != 0:
        return None
    qmax = (1 << (bits - 1)) - 1
    out_f, in_f = w.shape
    wg = w.float().view(out_f, in_f // group, group)
    hg = h.float().clamp_min(1e-8).view(1, in_f // group, group)
    maxabs = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    best_err = None
    best_shrink = None
    for shrink in shrink_grid:
        scale = (maxabs * float(shrink) / float(qmax)).clamp_min(1e-8)
        q = torch.round(wg / scale).clamp(-qmax, qmax)
        deq = q * scale
        err = ((deq - wg).pow(2) * hg).sum(dim=-1, keepdim=True)
        if best_err is None:
            best_err = err
            best_shrink = torch.full_like(err, float(shrink))
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_shrink = torch.where(take, torch.full_like(err, float(shrink)), best_shrink)
    return best_shrink


def choose_symmetric_3bit_shrink(w, h, group=G, shrink_grid=None):
    return choose_symmetric_nbit_shrink(w, h, 3, group, shrink_grid)


def symmetric_nbit_with_shrink(w, shrink, bits, group=G):
    if shrink is None or w.shape[-1] % group != 0:
        return symmetric_nbit(w, bits, group)
    qmax = (1 << (bits - 1)) - 1
    out_f, in_f = w.shape
    wg = w.view(out_f, in_f // group, group)
    scale = (wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * shrink.to(w.device, w.dtype) / float(qmax)).clamp_min(1e-8)
    q = torch.round(wg / scale).clamp(-qmax, qmax)
    return (q * scale).view_as(w)


def symmetric_3bit_with_shrink(w, shrink, group=G):
    return symmetric_nbit_with_shrink(w, shrink, 3, group)


def binary_absmean(w, group=G):
    """Bonsai-style Q1_0_g128 dequantized weight: sign bit times absmean scale."""
    wg = _groups(w, group)
    if wg is None:
        s = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        return s * torch.where(w >= 0, 1.0, -1.0)
    s = wg.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    b = torch.where(wg >= 0, 1.0, -1.0)
    return (s * b).view_as(w)


class STE3Bit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return affine_3bit(w)

    @staticmethod
    def backward(ctx, g):
        return g


class STESym3Bit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return symmetric_3bit(w)

    @staticmethod
    def backward(ctx, g):
        return g


class STEBinary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return binary_absmean(w)

    @staticmethod
    def backward(ctx, g):
        return g


class LowBitLinear(nn.Module):
    def __init__(self, lin: nn.Linear, mode: str):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.mode = mode
        self.weight = nn.Parameter(lin.weight.detach().clone().float())
        self.bias = None
        if lin.bias is not None:
            self.bias = nn.Parameter(lin.bias.detach().clone().float())

    def quantized_weight(self):
        if self.mode == "q3":
            return STE3Bit.apply(self.weight)
        if self.mode == "q3s":
            return STESym3Bit.apply(self.weight)
        if self.mode == "q1":
            return STEBinary.apply(self.weight)
        raise ValueError(f"unknown mode {self.mode}")

    def forward(self, x):
        wq = self.quantized_weight()
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, wq.to(x.dtype), b)


class BridgeBinaryLinear(nn.Module):
    """Progressively anneal from q3 bridge dequantization to q1 binary.

    The bridge path gives the model a high-retention compressed start; alpha=1
    is the target binary path. Backward remains STE through the latent weight.
    """
    def __init__(self, lin: nn.Linear, q3_shrink=None, bridge_bits=3):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        dev = lin.weight.device
        self.weight = nn.Parameter(lin.weight.detach().clone().float())
        self.scale_mult = nn.Parameter(torch.ones(lin.out_features, 1, dtype=torch.float32, device=dev))
        self.register_buffer("progress_alpha", torch.tensor(0.0, dtype=torch.float32, device=dev))
        self.bridge_bits = int(bridge_bits)
        if q3_shrink is not None:
            self.register_buffer("q3_shrink", q3_shrink.detach().clone().float())
        else:
            self.q3_shrink = None
        self.bias = None
        if lin.bias is not None:
            self.bias = nn.Parameter(lin.bias.detach().clone().float())

    def set_progress(self, alpha):
        self.progress_alpha.fill_(float(max(0.0, min(1.0, alpha))))

    def quantized_weight(self):
        alpha = self.progress_alpha.to(self.weight.dtype)
        q3 = symmetric_nbit_with_shrink(self.weight, self.q3_shrink, self.bridge_bits).detach()
        q1 = binary_absmean(self.weight).detach()
        mixed = self.weight + ((1.0 - alpha) * q3 + alpha * q1 - self.weight).detach()
        scale_mult = self.scale_mult.to(device=self.weight.device, dtype=self.weight.dtype).clamp(0.25, 4.0)
        return scale_mult * mixed

    def forward(self, x):
        wq = self.quantized_weight()
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, wq.to(x.dtype), b)


def convert_lowbit(model, mode, verbose=True, q3_shrinks=None, bridge_bits=None):
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    n = 0
    for parent_name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                if mode == "bridge_binary":
                    full = f"{parent_name}.{child_name}" if parent_name else child_name
                    bits = bridge_bits.get(full, 3) if bridge_bits else 3
                    repl = BridgeBinaryLinear(child, q3_shrinks.get(full) if q3_shrinks else None, bridge_bits=bits)
                elif mode in ("q3", "q3s", "q1"):
                    repl = LowBitLinear(child, mode)
                else:
                    raise ValueError(f"unknown lowbit mode {mode}")
                setattr(module, child_name, repl)
                n += 1
    if verbose:
        print(f"[lowbit] converted {n} linear layers to {mode}")
    return model


def freeze_for_lowbit(model):
    trainable, frozen = 0, 0
    for name, p in model.named_parameters():
        if "embed_tokens" in name or "lm_head" in name:
            p.requires_grad_(False)
            frozen += p.numel()
        else:
            p.requires_grad_(True)
            trainable += p.numel()
    print(f"[lowbit] trainable {trainable/1e6:.1f}M params, frozen {frozen/1e6:.1f}M")
    return model


def set_bridge_alpha(model, alpha):
    n = 0
    for module in model.modules():
        if isinstance(module, BridgeBinaryLinear):
            module.set_progress(alpha)
            n += 1
    return n


@torch.no_grad()
def bake_lowbit_for_inference(model, dtype=torch.bfloat16):
    n = 0
    for _, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, (LowBitLinear, BridgeBinaryLinear)):
                wq = child.quantized_weight().to(dtype)
                lin = nn.Linear(child.in_features, child.out_features,
                                bias=child.bias is not None).to(wq.device, dtype)
                lin.weight.data.copy_(wq)
                if child.bias is not None:
                    lin.bias.data.copy_(child.bias.to(dtype))
                setattr(module, child_name, lin)
                n += 1
    print(f"[lowbit] baked {n} low-bit layers to plain Linear")
    return model


@torch.no_grad()
def quant_error_report(model):
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, LowBitLinear):
            w = module.weight.detach()
            if module.mode == "q1":
                q = binary_absmean(w)
            elif module.mode == "q3s":
                q = symmetric_3bit(w)
            else:
                q = affine_3bit(w)
            denom = w.float().pow(2).mean().sqrt().clamp_min(1e-8)
            rows.append((name, module.mode, ((q - w).float().pow(2).mean().sqrt() / denom).item()))
        elif isinstance(module, BridgeBinaryLinear):
            w = module.weight.detach()
            q = module.quantized_weight()
            denom = w.float().pow(2).mean().sqrt().clamp_min(1e-8)
            rows.append((name, "bridge_binary", ((q - w).float().pow(2).mean().sqrt() / denom).item()))
    return rows
