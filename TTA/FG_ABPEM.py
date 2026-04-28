"""
Flow-Gated Attention Bootstrapping for ABPEM-style multimodal TTA.

Drop-in purpose:
    Replace the original ABPEM/READ TTA module with this file, or import
    FlowGatedABPEM from this module.  For minimal disruption, the alias
    READ = FlowGatedABPEM is provided at the end.

Core changes relative to the provided ABPEM code:
    1. PEM is no longer averaged over all samples blindly. It is weighted by
       a Flow-based update gate.
    2. Attention bootstrapping is no longer symmetric/uniform. Cross-modal
       attention is bootstrapped toward the self-attention of the more reliable
       modality according to Flow Normalization reliability.
    3. Flow reliability is NOT used as a class-level pseudo-label teacher.
       It only controls test-time update risk and attention bootstrapping.
"""

import math
import random
from copy import deepcopy
from typing import Dict, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.jit
from torch.cuda.amp import autocast, GradScaler

try:
    from .flow_guided import FlowReliabilityBundle
except Exception:  # allows static import/debug outside package
    FlowReliabilityBundle = None


# ---------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------

class Cache:
    def __init__(self, size) -> None:
        self.features = []
        self.sample_attns = []
        self.labels = []
        self.size = size

    def update(self):
        if len(self.features) > self.size:
            self.features = self.features[1:]
        if len(self.sample_attns) > self.size:
            self.sample_attns = self.sample_attns[1:]
        if len(self.labels) > self.size:
            self.labels = self.labels[1:]

    def sample_feature(self):
        idx = random.randint(0, len(self.features) - 1)
        return self.features[idx]


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def _get_base_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def _safe_probs(logits: torch.Tensor) -> torch.Tensor:
    logits = torch.nan_to_num(logits.float(), nan=0.0, posinf=30.0, neginf=-30.0)
    probs = logits.softmax(dim=-1)
    probs = torch.nan_to_num(probs, nan=1e-6, posinf=1.0, neginf=1e-6).clamp_min(1e-6)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def _safe_reliability(r: torch.Tensor) -> torch.Tensor:
    r = torch.nan_to_num(r.float(), nan=0.5, posinf=0.5, neginf=0.5).clamp_min(1e-6)
    return r / r.sum(dim=-1, keepdim=True).clamp_min(1e-6)


def _weighted_mean(x: torch.Tensor, w: Optional[torch.Tensor], eps: float = 1e-6) -> torch.Tensor:
    if w is None:
        return x.mean()
    w = torch.nan_to_num(w.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    while w.ndim < x.ndim:
        w = w.unsqueeze(-1)
    denom = w.sum().clamp_min(eps)
    return (x * w).sum() / denom


def kl_div_gaussian(p_mean, p_std, q_mean, q_std, eps: float = 1e-6):
    """Element-wise KL between univariate Gaussians parameterized by mean/std.

    This follows the ABPEM-style code structure, where attention blocks are
    summarized by mean/std. q_* can be detached outside this function to make
    it a bootstrapping target.
    """
    p_std = p_std.clamp_min(eps)
    q_std = q_std.clamp_min(eps)
    return torch.log(q_std / p_std) + (p_std.pow(2) + (p_mean - q_mean).pow(2)) / (2.0 * q_std.pow(2)) - 0.5


def _sym_kl_prob(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    p = torch.nan_to_num(p.float(), nan=1e-6, posinf=1.0, neginf=1e-6).clamp_min(1e-6)
    q = torch.nan_to_num(q.float(), nan=1e-6, posinf=1.0, neginf=1e-6).clamp_min(1e-6)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    return 0.5 * ((p * (p.log() - q.log())).sum(dim=-1) + (q * (q.log() - p.log())).sum(dim=-1))


# ---------------------------------------------------------------------
# CAV-MAE helpers for Flow features / unimodal probabilities
# ---------------------------------------------------------------------

@torch.no_grad()
def extract_modality_tokens(model: nn.Module, a: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract modality-specific tokens before fusion for CAV-MAE-like backbones."""
    base = _get_base_model(model)

    aa = a.unsqueeze(1).transpose(2, 3)
    aa = base.patch_embed_a(aa)
    aa = aa + base.pos_embed_a + base.modality_a

    vv = base.patch_embed_v(v)
    vv = vv + base.pos_embed_v + base.modality_v

    for blk in base.blocks_a:
        aa, _ = blk(aa)
    for blk in base.blocks_v:
        vv, _ = blk(vv)
    return aa, vv


@torch.no_grad()
def modality_only_logits(model: nn.Module, a: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Approximate audio-only/video-only logits for Flow conditioning.

    This is used only for reliability cues. The final prediction is still the
    original multimodal prediction after TTA.
    """
    base = _get_base_model(model)
    tok_a, tok_v = extract_modality_tokens(model, a, v)

    u_a = tok_a
    for blk in base.blocks_u:
        u_a, _ = blk(u_a)
    u_a = base.norm(u_a).mean(dim=1)

    s_a = tok_a
    for blk in base.blocks_u:
        s_a, _ = blk(s_a, "a")
    s_a = base.norm_a(s_a).mean(dim=1)
    logits_a = base.mlp_head((u_a + s_a) / 2.0)

    u_v = tok_v
    for blk in base.blocks_u:
        u_v, _ = blk(u_v)
    u_v = base.norm(u_v).mean(dim=1)

    s_v = tok_v
    for blk in base.blocks_u:
        s_v, _ = blk(s_v, "v")
    s_v = base.norm_v(s_v).mean(dim=1)
    logits_v = base.mlp_head((u_v + s_v) / 2.0)

    return (
        torch.nan_to_num(logits_a, nan=0.0, posinf=30.0, neginf=-30.0),
        torch.nan_to_num(logits_v, nan=0.0, posinf=30.0, neginf=-30.0),
    )


@torch.no_grad()
def _features_from_cached_or_model(
    model: nn.Module,
    a: torch.Tensor,
    v: torch.Tensor,
    cached_av_feat: Any = None,
    audio_token_num: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Robustly obtain [B, D] audio/video features for Flow.

    If the model returns cached_av_feat in a useful format, use it. Otherwise
    fall back to extracting modality tokens from the CAV-MAE backbone.
    """
    if cached_av_feat is not None:
        try:
            if isinstance(cached_av_feat, (tuple, list)) and len(cached_av_feat) >= 2:
                fa, fv = cached_av_feat[0], cached_av_feat[1]
                if torch.is_tensor(fa) and torch.is_tensor(fv):
                    if fa.ndim == 3:
                        fa = fa.mean(dim=1)
                    if fv.ndim == 3:
                        fv = fv.mean(dim=1)
                    if fa.ndim == 2 and fv.ndim == 2 and fa.shape[0] == a.shape[0] and fv.shape[0] == a.shape[0]:
                        return fa.float(), fv.float()

            if torch.is_tensor(cached_av_feat):
                feat = cached_av_feat
                if feat.ndim == 3:
                    # [B, N_a + N_v, D]
                    n = feat.shape[1]
                    n_a = int(audio_token_num) if audio_token_num is not None else n // 2
                    n_a = max(1, min(n - 1, n_a))
                    return feat[:, :n_a].mean(dim=1).float(), feat[:, n_a:].mean(dim=1).float()
                if feat.ndim == 2:
                    # [B, 2D] or [B, D]; [B, D] cannot be split reliably.
                    if feat.shape[-1] % 2 == 0:
                        d = feat.shape[-1] // 2
                        return feat[:, :d].float(), feat[:, d:].float()
        except Exception:
            pass

    tok_a, tok_v = extract_modality_tokens(model, a, v)
    return tok_a.mean(dim=1).float(), tok_v.mean(dim=1).float()


@torch.no_grad()
def compute_flow_info(
    model: nn.Module,
    a: torch.Tensor,
    v: torch.Tensor,
    args,
    flow_bundle: Optional[nn.Module] = None,
    logits_mm: Optional[torch.Tensor] = None,
    cached_av_feat: Any = None,
) -> Dict[str, torch.Tensor]:
    """Compute Flow Normalization reliability and diagnostics.

    This function is deliberately defensive: if Flow fails, it falls back to
    entropy-based reliability so the evaluation will not crash.
    """
    device = a.device
    if logits_mm is None:
        base = _get_base_model(model)
        logits_mm, _ = base.forward_eval(a=a, v=v, mode=args.testmode, args=args)
    logits_mm = torch.nan_to_num(logits_mm.detach(), nan=0.0, posinf=30.0, neginf=-30.0)
    probs_mm = _safe_probs(logits_mm)

    # By default, do NOT call approximate unimodal classifiers.
    # In the current ABPEM/CAV-MAE implementation, manually replaying blocks_u
    # may hit attention signature mismatches and also changes the baseline path.
    # Flow conditioning with fused probabilities is stable and sufficient for
    # source-manifold deviation estimation. Enable --fg-use-unimodal-probs only
    # as an ablation after verifying modality_only_logits works in your repo.
    if bool(getattr(args, "fg_use_unimodal_probs", False)):
        try:
            logits_a, logits_v = modality_only_logits(model, a, v)
            probs_a, probs_v = _safe_probs(logits_a), _safe_probs(logits_v)
        except Exception as exc:
            if bool(getattr(args, "fg_debug", False)):
                print(f"[FG-ABPEM warning] modality_only_logits failed, use fused probs as fallback: {repr(exc)}")
            logits_a, logits_v = logits_mm, logits_mm
            probs_a, probs_v = probs_mm, probs_mm
    else:
        logits_a, logits_v = logits_mm, logits_mm
        probs_a, probs_v = probs_mm, probs_mm

    dummy = torch.zeros(logits_mm.shape[0], device=device)

    if flow_bundle is None:
        ent_a = -(probs_a * probs_a.log()).sum(dim=-1)
        ent_v = -(probs_v * probs_v.log()).sum(dim=-1)
        scores = torch.stack([-ent_a, -ent_v], dim=-1)
        reliability = _safe_reliability(torch.softmax(scores, dim=-1)).to(device)
        return {
            "reliability": reliability,
            "probs_mm": probs_mm,
            "probs_a": probs_a,
            "probs_v": probs_v,
            "energy_a": ent_a,
            "energy_v": ent_v,
            "raw_energy_a": ent_a,
            "raw_energy_v": ent_v,
            "cons_a": _sym_kl_prob(probs_a, probs_mm),
            "cons_v": _sym_kl_prob(probs_v, probs_mm),
            "flow_ok": torch.zeros((), device=device),
            "delta_a": dummy,
            "delta_v": dummy,
        }

    try:
        audio_token_num = getattr(args, "audio_token_num", None)
        feat_a, feat_v = _features_from_cached_or_model(
            model=model,
            a=a,
            v=v,
            cached_av_feat=cached_av_feat,
            audio_token_num=audio_token_num,
        )

        with torch.cuda.amp.autocast(enabled=False):
            # New flow_guided.py supports reliability_tau and force_analytic.
            # Older versions do not, so we catch TypeError below.
            try:
                _, _, rel_out = flow_bundle(
                    feat_a=feat_a.float(),
                    feat_v=feat_v.float(),
                    probs_fused=probs_mm.float(),
                    probs_audio=probs_a.float(),
                    probs_video=probs_v.float(),
                    reliability_tau=float(getattr(args, "fg_reliability_tau", 1.0)),
                    force_analytic=not bool(getattr(args, "fg_use_calibrator", False)),
                )
            except TypeError:
                _, _, rel_out = flow_bundle(
                    feat_a=feat_a.float(),
                    feat_v=feat_v.float(),
                    probs_fused=probs_mm.float(),
                    probs_audio=probs_a.float(),
                    probs_video=probs_v.float(),
                )

        reliability = _safe_reliability(rel_out.reliability).to(device)
        energy_a = getattr(rel_out, "energy_a", dummy).detach()
        energy_v = getattr(rel_out, "energy_v", dummy).detach()
        raw_energy_a = getattr(rel_out, "raw_energy_a", energy_a).detach()
        raw_energy_v = getattr(rel_out, "raw_energy_v", energy_v).detach()

        if not hasattr(compute_flow_info, "_dbg_cnt"):
            compute_flow_info._dbg_cnt = 0
        if bool(getattr(args, "fg_debug", False)) and compute_flow_info._dbg_cnt < int(getattr(args, "fg_debug_batches", 5)):
            print(
                f"[FG-ABPEM Flow] ra={reliability[:, 0].mean().item():.3f}, "
                f"rv={reliability[:, 1].mean().item():.3f}, "
                f"Ea={energy_a.mean().item():.3f}, Ev={energy_v.mean().item():.3f}, "
                f"rawEa={raw_energy_a.mean().item():.3f}, rawEv={raw_energy_v.mean().item():.3f}"
            )
            compute_flow_info._dbg_cnt += 1

        return {
            "reliability": reliability,
            "probs_mm": probs_mm,
            "probs_a": probs_a,
            "probs_v": probs_v,
            "energy_a": energy_a,
            "energy_v": energy_v,
            "raw_energy_a": raw_energy_a,
            "raw_energy_v": raw_energy_v,
            "cons_a": getattr(rel_out, "cons_a", _sym_kl_prob(probs_a, probs_mm)).detach(),
            "cons_v": getattr(rel_out, "cons_v", _sym_kl_prob(probs_v, probs_mm)).detach(),
            "delta_a": getattr(rel_out, "delta_a", dummy).detach(),
            "delta_v": getattr(rel_out, "delta_v", dummy).detach(),
            "flow_ok": torch.ones((), device=device),
        }
    except Exception as exc:
        if bool(getattr(args, "fg_debug", False)):
            print(f"[FG-ABPEM warning] Flow failed, fallback to entropy reliability: {repr(exc)}")
        ent_a = -(probs_a * probs_a.log()).sum(dim=-1)
        ent_v = -(probs_v * probs_v.log()).sum(dim=-1)
        scores = torch.stack([-ent_a, -ent_v], dim=-1)
        reliability = _safe_reliability(torch.softmax(scores, dim=-1)).to(device)
        return {
            "reliability": reliability,
            "probs_mm": probs_mm,
            "probs_a": probs_a,
            "probs_v": probs_v,
            "energy_a": ent_a,
            "energy_v": ent_v,
            "raw_energy_a": ent_a,
            "raw_energy_v": ent_v,
            "cons_a": _sym_kl_prob(probs_a, probs_mm),
            "cons_v": _sym_kl_prob(probs_v, probs_mm),
            "flow_ok": torch.zeros((), device=device),
            "delta_a": dummy,
            "delta_v": dummy,
        }


# ---------------------------------------------------------------------
# Flow-Gated ABPEM
# ---------------------------------------------------------------------

class FlowGatedABPEM(nn.Module):
    """ABPEM with Flow-guided attention bootstrapping and update gating."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        args,
        flow_bundle: Optional[nn.Module] = None,
        steps: int = 1,
        episodic: bool = False,
    ):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "FlowGatedABPEM requires >= 1 step(s)"
        self.episodic = episodic
        self.args = args
        self.scaler = GradScaler()
        self.device = device
        self.flow_bundle = flow_bundle
        if self.flow_bundle is not None:
            self.flow_bundle.freeze()
            self.flow_bundle.to(device)

    def forward(self, x, adapt_flag, labels=None):
        loss = None
        outputs = None
        for _ in range(self.steps):
            if adapt_flag:
                outputs, loss = forward_and_adapt(
                    x=x,
                    model=self.model,
                    optimizer=self.optimizer,
                    args=self.args,
                    scaler=self.scaler,
                    labels=labels,
                    flow_bundle=self.flow_bundle,
                )
            else:
                outputs, loss = forward_without_adapt(
                    x=x,
                    model=self.model,
                    args=self.args,
                    labels=labels,
                    flow_bundle=self.flow_bundle,
                )
        return outputs, loss


def _infer_audio_token_num(attn_raw: torch.Tensor, args) -> int:
    total = attn_raw.shape[-1]
    n_a = int(getattr(args, "audio_token_num", total // 2))
    n_a = max(1, min(total - 1, n_a))
    return n_a


def _attention_bootstrap_loss_vector(
    attn_raw: torch.Tensor,
    reliability: torch.Tensor,
    args,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Baseline-preserving Flow residual attention bootstrapping.

    Original ABPEM:
        L_abpem = KL(v2a || a2a) + KL(a2v || v2v)

    Flow residual version:
        L_flow = w_a * KL(v2a || a2a) + w_v * KL(a2v || v2v),
        where [w_a, w_v] = 2 * normalize([r_a, r_v]).

        L = (1 - mix) * L_abpem + mix * L_flow.

    Therefore mix=0 exactly preserves the ABPEM attention loss scale, and
    mix>0 only changes the bootstrapping direction without shrinking the loss.
    """
    n_a = _infer_audio_token_num(attn_raw, args)
    eps = float(getattr(args, "fg_attn_std_eps", 1e-6))

    attn_raw_a2a = attn_raw[:, :n_a, :n_a]
    attn_raw_v2v = attn_raw[:, n_a:, n_a:]
    attn_raw_a2v = attn_raw[:, :n_a, n_a:]
    attn_raw_v2a = attn_raw[:, n_a:, :n_a]

    # Self-attention statistics are targets, so they are detached.
    a2a_mean = attn_raw_a2a.mean(dim=(1, 2)).detach()
    v2v_mean = attn_raw_v2v.mean(dim=(1, 2)).detach()
    a2a_std = attn_raw_a2a.std(dim=(1, 2), unbiased=False).detach().clamp_min(eps)
    v2v_std = attn_raw_v2v.std(dim=(1, 2), unbiased=False).detach().clamp_min(eps)

    a2v_mean = attn_raw_a2v.mean(dim=(1, 2))
    v2a_mean = attn_raw_v2a.mean(dim=(1, 2))
    a2v_std = attn_raw_a2v.std(dim=(1, 2), unbiased=False).clamp_min(eps)
    v2a_std = attn_raw_v2a.std(dim=(1, 2), unbiased=False).clamp_min(eps)

    # Per-sample KLs. v2a is bootstrapped by audio self-attention;
    # a2v is bootstrapped by video self-attention.
    kld_v2a_to_a = kl_div_gaussian(v2a_mean, v2a_std, a2a_mean, a2a_std, eps=eps)
    kld_a2v_to_v = kl_div_gaussian(a2v_mean, a2v_std, v2v_mean, v2v_std, eps=eps)
    loss_abpem = kld_v2a_to_a + kld_a2v_to_v

    r = reliability.detach().clamp_min(1e-6)
    power = float(getattr(args, "fg_attn_reliability_power", 1.0))
    if power != 1.0:
        r = r.pow(power)
    r = r / r.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    # Preserve total scale: when r=[0.5,0.5], weights=[1,1].
    w_audio = 2.0 * r[:, 0]
    w_video = 2.0 * r[:, 1]
    loss_flow = w_audio * kld_v2a_to_a + w_video * kld_a2v_to_v

    mix = float(getattr(args, "fg_flow_attn_mix", 0.0))
    mix = max(0.0, min(1.0, mix))
    loss_vec = (1.0 - mix) * loss_abpem + mix * loss_flow

    aux = {
        "kld_v2a_to_a": kld_v2a_to_a.detach(),
        "kld_a2v_to_v": kld_a2v_to_v.detach(),
        "loss_abpem_attn": loss_abpem.detach(),
        "loss_flow_attn": loss_flow.detach(),
        "w_audio_attn": w_audio.detach(),
        "w_video_attn": w_video.detach(),
        "fg_flow_attn_mix": torch.tensor(mix, device=attn_raw.device),
    }
    return loss_vec, aux

def _compute_gates(pred: torch.Tensor, reliability: torch.Tensor, args) -> Dict[str, torch.Tensor]:
    """Compute sample-wise PEM gate and attention gate."""
    conf = pred.max(dim=-1).values.detach()
    r_max = reliability.max(dim=-1).values.detach()
    r_gap = (reliability[:, 0] - reliability[:, 1]).abs().detach()

    conf_thresh = float(getattr(args, "fg_conf_thresh", 0.55))
    gap_low = float(getattr(args, "fg_pem_gap_low", 0.15))
    gap_high = float(getattr(args, "fg_pem_gap_high", 0.60))

    # Fused prediction must be at least moderately confident.
    conf_gate = (conf >= conf_thresh).float()

    # PEM is risky when the modality reliability gap is very large, because
    # fused prediction may already be dominated by a corrupted modality.
    if gap_high <= gap_low:
        pem_gap_gate = torch.ones_like(r_gap)
    else:
        pem_gap_gate = 1.0 - ((r_gap - gap_low) / (gap_high - gap_low)).clamp(0.0, 1.0)

    pem_gate = conf_gate * pem_gap_gate

    # Attention bootstrapping benefits from a clear reliability estimate, so
    # it is strengthened by flow_conf rather than suppressed by it.
    flow_conf = ((r_max - 0.5) * 2.0).clamp(0.0, 1.0)
    min_attn_gate = float(getattr(args, "fg_min_attn_gate", 0.25))
    attn_gate = conf_gate * (min_attn_gate + (1.0 - min_attn_gate) * flow_conf)

    # Batch-level gate for the balance term. This prevents balance loss from
    # dominating when most samples are unsafe for PEM.
    batch_gate = pem_gate.mean().detach()

    return {
        "conf": conf,
        "r_gap": r_gap,
        "flow_conf": flow_conf,
        "conf_gate": conf_gate,
        "pem_gate": pem_gate.detach(),
        "attn_gate": attn_gate.detach(),
        "batch_gate": batch_gate,
    }


@torch.enable_grad()
def forward_and_adapt(
    x,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    args,
    scaler: GradScaler,
    labels=None,
    flow_bundle: Optional[nn.Module] = None,
):
    """Forward and adapt model on one target batch."""
    if not hasattr(args, "counter"):
        args.counter = 0
    args.counter += 1

    a, v = x

    # ---------------------------------------------------------------
    # 1. Forward exactly as ABPEM, keeping attention and cached features
    # ---------------------------------------------------------------
    with autocast():
        outputs, attn_raw, cached_av_feat = model.module.forward_eval(
            a=a,
            v=v,
            mode=args.testmode,
            args=args,
            stage="adapt",
            labels=labels,
            ret_av_feat=True,
            output_embedding=True,
        )

    pred = _safe_probs(outputs)

    # ---------------------------------------------------------------
    # 2. Original ABPEM losses: balance + PEM
    #    Baseline-preserving by default: PEM is not gated unless
    #    --fg-gate-pem is explicitly enabled.
    # ---------------------------------------------------------------
    if bool(getattr(args, "fix_loss_bal", False)):
        p_sum = pred.mean(dim=-2)
        loss_bal = - (p_sum * p_sum.clamp_min(1e-6).log()).sum()
    else:
        p_sum = pred.sum(dim=-2)
        loss_bal = - (p_sum.softmax(dim=0) * p_sum.log_softmax(dim=0)).sum()

    ent_all = -pred * torch.log(pred + 1e-6)
    ent_idx = torch.sort(pred, dim=-1, descending=True)[1]
    prime_ent_k = int(getattr(args, "prime_ent_k", 1))
    prime_ent = torch.gather(ent_all, dim=-1, index=ent_idx[:, :prime_ent_k]).sum(dim=-1)

    # ---------------------------------------------------------------
    # 3. Flow Normalization reliability
    # ---------------------------------------------------------------
    flow_info = compute_flow_info(
        model=model,
        a=a,
        v=v,
        args=args,
        flow_bundle=flow_bundle,
        logits_mm=outputs,
        cached_av_feat=cached_av_feat,
    )
    reliability = flow_info["reliability"].detach()

    gates = _compute_gates(pred=pred, reliability=reliability, args=args)
    pem_gate = gates["pem_gate"]
    attn_gate = gates["attn_gate"]
    batch_gate = gates["batch_gate"]

    if bool(getattr(args, "fg_gate_pem", False)):
        # Optional ablation: Flow-gated PEM. Disabled by default because it can
        # weaken a strong ABPEM baseline.
        if pem_gate.sum().item() > 1e-6:
            loss_ra = _weighted_mean(prime_ent, pem_gate)
        else:
            loss_ra = prime_ent.mean() * 0.0
    else:
        loss_ra = prime_ent.mean()

    # ---------------------------------------------------------------
    # 4. Flow-Gated Attention Bootstrapping
    # ---------------------------------------------------------------
    loss_attn_vec, attn_aux = _attention_bootstrap_loss_vector(attn_raw, reliability, args)
    if bool(getattr(args, "fg_gate_attn", False)):
        # Optional ablation: additionally gate attention loss by sample risk.
        # Disabled by default to preserve ABPEM loss scale.
        if attn_gate.sum().item() > 1e-6:
            loss_attn = _weighted_mean(loss_attn_vec, attn_gate)
        else:
            loss_attn = loss_attn_vec.mean() * 0.0
    else:
        loss_attn = loss_attn_vec.mean()

    # ---------------------------------------------------------------
    # 5. Total loss
    #    Baseline-preserving by default. Balance is not gated unless
    #    --fg-gate-balance is explicitly enabled.
    # ---------------------------------------------------------------
    ent_weight = float(getattr(args, "ent_weight", 1.0))
    bal_weight = float(getattr(args, "bal_weight", 1.0))
    attn_weight = float(getattr(args, "attn_weight", 1.0))

    gate_balance = bool(getattr(args, "fg_gate_balance", False))
    bal_gate = batch_gate if gate_balance else torch.ones_like(batch_gate)

    loss = loss_ra * ent_weight - loss_bal * bal_weight * bal_gate + loss_attn * attn_weight

    optimizer.zero_grad(set_to_none=True)
    if not (ent_weight == 0.0 and bal_weight == 0.0 and attn_weight == 0.0):
        scaler.scale(loss).backward()

        # Optional gradient clipping for stability.
        max_grad_norm = float(getattr(args, "fg_grad_clip", 0.0))
        if max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(collect_params(model)[0], max_grad_norm)

        scaler.step(optimizer)
        scaler.update()

    # ---------------------------------------------------------------
    # 6. Test forward. No posterior fusion: Flow is not a class teacher.
    # ---------------------------------------------------------------
    with torch.no_grad():
        with autocast():
            outputs2, _ = model.module.forward_eval(
                a=a,
                v=v,
                mode=args.testmode,
                args=args,
                stage="test",
                labels=labels,
                av_feat=cached_av_feat,
            )
        pred_before = outputs.detach().argmax(dim=-1)
        pred_after = outputs2.detach().argmax(dim=-1)

        # adapt stage may return 2B predictions while test stage returns B predictions.
        # flip is only a diagnostic metric, so compare the aligned part safely.
        n_cmp = min(pred_before.shape[0], pred_after.shape[0])

        if n_cmp > 0:
            flip = (pred_before[:n_cmp] != pred_after[:n_cmp]).float().mean()
        else:
            flip = outputs2.new_tensor(0.0)

    loss_dict = {
        "loss_total": float(loss.detach().item()),
        "loss_pem": float(loss_ra.detach().item()),
        "loss_bal": float(loss_bal.detach().item()),
        "loss_attn": float(loss_attn.detach().item()),
        "r_audio": float(reliability[:, 0].mean().item()),
        "r_video": float(reliability[:, 1].mean().item()),
        "r_gap": float(gates["r_gap"].mean().item()),
        "flow_conf": float(gates["flow_conf"].mean().item()),
        "pem_gate": float(pem_gate.mean().item()),
        "attn_gate": float(attn_gate.mean().item()),
        "batch_gate": float(batch_gate.item()),
        "kld_v2a_to_a": float(attn_aux["kld_v2a_to_a"].mean().item()),
        "kld_a2v_to_v": float(attn_aux["kld_a2v_to_v"].mean().item()),
        "w_audio_attn": float(attn_aux.get("w_audio_attn", torch.ones_like(reliability[:, 0])).mean().item()),
        "w_video_attn": float(attn_aux.get("w_video_attn", torch.ones_like(reliability[:, 1])).mean().item()),
        "fg_flow_attn_mix": float(getattr(args, "fg_flow_attn_mix", 0.0)),
        "Ea": float(flow_info["energy_a"].mean().item()),
        "Ev": float(flow_info["energy_v"].mean().item()),
        "rawEa": float(flow_info["raw_energy_a"].mean().item()),
        "rawEv": float(flow_info["raw_energy_v"].mean().item()),
        "flow_ok": float(flow_info["flow_ok"].item()),
        "flip": float(flip.item()),
    }

    return (outputs, outputs2), loss_dict


@torch.no_grad()
def forward_without_adapt(
    x,
    model: nn.Module,
    args,
    labels=None,
    flow_bundle: Optional[nn.Module] = None,
):
    a, v = x
    base = _get_base_model(model)
    try:
        outputs, attn_raw = base.forward_eval(a=a, v=v, mode=args.testmode, args=args)
    except TypeError:
        outputs, attn_raw = base.forward_eval(a=a, v=v, mode=args.testmode)

    flow_info = compute_flow_info(model, a, v, args, flow_bundle=flow_bundle, logits_mm=outputs)
    reliability = flow_info["reliability"]
    outputs_pair = (outputs, outputs)
    loss_dict = {
        "loss_total": 0.0,
        "loss_pem": 0.0,
        "loss_bal": 0.0,
        "loss_attn": 0.0,
        "r_audio": float(reliability[:, 0].mean().item()),
        "r_video": float(reliability[:, 1].mean().item()),
        "r_gap": float((reliability[:, 0] - reliability[:, 1]).abs().mean().item()),
        "flow_conf": float(((reliability.max(dim=-1).values - 0.5) * 2.0).clamp(0.0, 1.0).mean().item()),
        "pem_gate": 0.0,
        "attn_gate": 0.0,
        "batch_gate": 0.0,
        "kld_v2a_to_a": 0.0,
        "kld_a2v_to_v": 0.0,
        "Ea": float(flow_info["energy_a"].mean().item()),
        "Ev": float(flow_info["energy_v"].mean().item()),
        "rawEa": float(flow_info["raw_energy_a"].mean().item()),
        "rawEv": float(flow_info["raw_energy_v"].mean().item()),
        "flow_ok": float(flow_info["flow_ok"].item()),
        "flip": 0.0,
    }
    return outputs_pair, loss_dict


# ---------------------------------------------------------------------
# Parameter collection / model configuration
# ---------------------------------------------------------------------

DEFAULT_REQUIRES_GRAD_LIST = [
    "module.blocks_u.0.attn.qa",
    "module.blocks_u.0.attn.ka",
    "module.blocks_u.0.attn.va",
    "blocks_u.0.attn.qa",
    "blocks_u.0.attn.ka",
    "blocks_u.0.attn.va",
]

EXTENDED_REQUIRES_GRAD_LIST = DEFAULT_REQUIRES_GRAD_LIST + [
    "module.blocks_u.0.attn.qv",
    "module.blocks_u.0.attn.kv",
    "module.blocks_u.0.attn.vv",
    "blocks_u.0.attn.qv",
    "blocks_u.0.attn.kv",
    "blocks_u.0.attn.vv",
]


def _requires_grad_list(args=None):
    if args is not None and bool(getattr(args, "fg_update_all_qkv", False)):
        return EXTENDED_REQUIRES_GRAD_LIST
    return DEFAULT_REQUIRES_GRAD_LIST


def collect_params(model, args=None):
    params_fusion_qkv = []
    names_fusion_qkv = []
    target_names = set(_requires_grad_list(args))

    for nm, m in model.named_modules():
        if nm in target_names:
            for np, p in m.named_parameters():
                if np in ["weight", "bias"]:
                    params_fusion_qkv.append(p)
                    names_fusion_qkv.append(f"{nm}.{np}")

    return params_fusion_qkv, names_fusion_qkv


def copy_model_and_optimizer(model, optimizer):
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model, args=None):
    model.train()
    model.requires_grad_(False)
    target_names = set(_requires_grad_list(args))

    for nm, m in model.named_modules():
        if nm in target_names:
            m.requires_grad_(True)

    return model


# Backward-compatible aliases.
READ = FlowGatedABPEM
FGABPEM = FlowGatedABPEM
