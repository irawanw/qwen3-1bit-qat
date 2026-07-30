"""Ternary QAT for Qwen3, using the EXACT quantizer reverse-engineered from Bonsai:
   s_g = mean(|w|) over each group of 128 along the input dim
   t   = round(clip(w / s_g, -1, +1))          (values in {-1,0,+1})
   w_q = s_g * t
Straight-through estimator: forward uses w_q, backward flows to the latent w.

Only 2-D weight matrices are ternarized (attn q/k/v/o, mlp gate/up/down).
Embedding / tied LM head is FROZEN at its RTN ternary value (measured Bonsai behaviour).
Norms/biases stay full precision & trainable.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

G = 128


def absmean_ternary(w, group=G):
    """Group-wise absmean ternarization along the input (last) dim. Returns w_q (same shape)."""
    out_f, in_f = w.shape
    if in_f % group != 0:
        # fall back to a single group per row if not divisible (keeps things robust)
        s = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
        t = torch.clamp(torch.round(w / s), -1, 1)
        return s * t
    wg = w.view(out_f, in_f // group, group)
    s = wg.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    t = torch.clamp(torch.round(wg / s), -1, 1)
    return (s * t).view(out_f, in_f)


class STETernary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        return absmean_ternary(w)

    @staticmethod
    def backward(ctx, g):
        return g  # straight-through


def ternarize_ste(w):
    return STETernary.apply(w)


class TernaryLinear(nn.Module):
    """Drop-in for nn.Linear: latent fp weight, ternarized on every forward via STE."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.weight = nn.Parameter(lin.weight.detach().clone().float())
        self.bias = None
        if lin.bias is not None:
            self.bias = nn.Parameter(lin.bias.detach().clone().float())

    def forward(self, x):
        wq = ternarize_ste(self.weight)
        return F.linear(x, wq.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)

    @torch.no_grad()
    def ternary_stats(self):
        wq = absmean_ternary(self.weight)
        t = torch.zeros_like(wq)
        wg = self.weight.view(self.out_features, -1, G)
        s = wg.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        t = torch.clamp(torch.round(wg / s), -1, 1)
        zero = (t == 0).float().mean().item()
        return dict(zero_frac=zero)


class ProgressiveTernaryLinear(nn.Module):
    """QAT linear that progressively moves from inherited FP weights to hard ternary.

    This is the ternary analogue of the progressive 1-bit schedule in BinaryLLM:
    early forwards preserve the pretrained solution, late forwards approach the
    deployment quantizer. A learnable row scale compensates quantization error.
    """

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.weight = nn.Parameter(lin.weight.detach().clone().float())
        self.scale_mult = nn.Parameter(torch.ones(lin.out_features, 1, dtype=torch.float32))
        self.register_buffer("progress_alpha", torch.tensor(0.0, dtype=torch.float32))
        self.bias = None
        if lin.bias is not None:
            self.bias = nn.Parameter(lin.bias.detach().clone().float())

    def set_progress(self, alpha):
        self.progress_alpha.fill_(float(max(0.0, min(1.0, alpha))))

    def _quantized_weight(self):
        alpha = self.progress_alpha.to(self.weight.dtype)
        scale = self.scale_mult.to(self.weight.dtype).clamp(0.25, 4.0)
        if float(self.progress_alpha.item()) <= 0.0:
            return scale * self.weight
        # Memory-light STE: forward moves toward hard ternary, backward remains
        # identity through the latent weight instead of building a quantizer graph.
        hard = absmean_ternary(self.weight).detach()
        mixed = self.weight + alpha * (hard - self.weight).detach()
        return scale * mixed

    def forward(self, x):
        wq = self._quantized_weight()
        return F.linear(x, wq.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)

    @torch.no_grad()
    def ternary_stats(self):
        wg = self.weight.view(self.out_features, -1, G)
        s = wg.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        t = torch.clamp(torch.round(wg / s), -1, 1)
        zero = (t == 0).float().mean().item()
        sm = self.scale_mult.detach()
        return dict(zero_frac=zero, scale_mean=sm.mean().item(), scale_std=sm.std().item(),
                    progress_alpha=float(self.progress_alpha.item()))


def set_progressive_alpha(model, alpha):
    n = 0
    for module in model.modules():
        if isinstance(module, ProgressiveTernaryLinear):
            module.set_progress(alpha)
            n += 1
    return n


def convert_to_ternary(model, verbose=True):
    """Replace attention & MLP Linear layers with TernaryLinear. Leaves embed/lm_head/norms alone."""
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    n = 0
    for name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, TernaryLinear(child))
                n += 1
    if verbose:
        print(f"[ternary_qat] converted {n} linear layers to ternary QAT")
    return model


def convert_to_progressive_ternary(model, verbose=True):
    """Replace attention & MLP Linear layers with progressive ternary QAT layers."""
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    n = 0
    for name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, ProgressiveTernaryLinear(child))
                n += 1
    if verbose:
        print(f"[ternary_qat] converted {n} linear layers to progressive ternary QAT")
    return model


@torch.no_grad()
def bake_for_inference(model, dtype=torch.float16):
    """Replace every TernaryLinear with a plain nn.Linear holding the dequantized
    ternary weight (computed ONCE). Inference then uses a standard fast matmul
    instead of re-ternarizing on every forward. Identical numerics to the STE path."""
    n = 0
    for name, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, (TernaryLinear, ProgressiveTernaryLinear)):
                if isinstance(child, ProgressiveTernaryLinear):
                    wq = child._quantized_weight().to(dtype)
                else:
                    wq = absmean_ternary(child.weight).to(dtype)
                lin = nn.Linear(child.in_features, child.out_features,
                                bias=child.bias is not None).to(wq.device, dtype)
                lin.weight.data.copy_(wq)
                if child.bias is not None:
                    lin.bias.data.copy_(child.bias.to(dtype))
                setattr(module, child_name, lin)
                n += 1
    print(f"[ternary_qat] baked {n} ternary layers to plain Linear for fast inference")
    return model


def freeze_non_ternary(model):
    """Freeze everything that Bonsai left frozen: embeddings (tied => also lm_head) stay fixed.
    Norms remain trainable. Only TernaryLinear params + norm params get grads."""
    trainable, frozen = 0, 0
    for name, p in model.named_parameters():
        is_embed = "embed_tokens" in name or "lm_head" in name
        if is_embed:
            p.requires_grad_(False)
            frozen += p.numel()
        else:
            p.requires_grad_(True)
            trainable += p.numel()
    print(f"[ternary_qat] trainable {trainable/1e6:.1f}M params, frozen {frozen/1e6:.1f}M (embed/lm_head)")
    return model
