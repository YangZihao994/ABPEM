import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, depth: int = 2):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(max(depth - 1, 1)):
            layers += [nn.Linear(d, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)]
            d = hidden_dim
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AffineCoupling(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, cond_dim: int, mask: torch.Tensor, clamp: float = 2.0):
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.clamp = clamp
        self.register_buffer("mask", mask.view(1, dim))
        in_dim = dim + cond_dim
        self.scale_net = _MLP(in_dim, hidden_dim, dim, depth=3)
        self.shift_net = _MLP(in_dim, hidden_dim, dim, depth=3)

    def _get_st(self, x: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        masked_x = x * self.mask
        inp = torch.cat([masked_x, cond], dim=-1)
        s = torch.tanh(self.scale_net(inp)) * self.clamp
        t = self.shift_net(inp)
        s = s * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        return s, t

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s, t = self._get_st(x, cond)
        y = x * torch.exp(s) + t
        logdet = s.sum(dim=-1)
        return y, logdet

    def inverse(self, y: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        s, t = self._get_st(y, cond)
        x = (y - t) * torch.exp(-s)
        logdet = (-s).sum(dim=-1)
        return x, logdet


class ConditionalRealNVP(nn.Module):
    """
    Conditional RealNVP used as a source-domain feature density model.

    Note:
        nll() already returns per-dimension negative log-likelihood.
        Do NOT divide it by feature dimension again outside this class.
    """
    def __init__(self, dim: int, n_class: int, hidden_dim: int = 512, cond_dim: int = 128, num_coupling: int = 6):
        super().__init__()
        self.dim = dim
        self.n_class = n_class
        self.cond_embed = nn.Sequential(nn.Linear(n_class, cond_dim), nn.GELU(), nn.LayerNorm(cond_dim))
        masks = []
        for i in range(num_coupling):
            mask = torch.zeros(dim)
            mask[i % 2 :: 2] = 1.0
            masks.append(mask)
        self.layers = nn.ModuleList([AffineCoupling(dim, hidden_dim, cond_dim, mask=m) for m in masks])

    def _cond(self, cond_probs: Optional[torch.Tensor], batch: int, device: torch.device) -> torch.Tensor:
        if cond_probs is None:
            cond_probs = torch.full((batch, self.n_class), 1.0 / self.n_class, device=device)
        cond_probs = torch.nan_to_num(cond_probs.float(), nan=1.0 / self.n_class, posinf=1.0, neginf=0.0)
        cond_probs = cond_probs.clamp_min(1e-6)
        cond_probs = cond_probs / cond_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.cond_embed(cond_probs)

    def encode(self, x: torch.Tensor, cond_probs: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        cond = self._cond(cond_probs, x.shape[0], x.device)
        z = x
        total_logdet = x.new_zeros(x.shape[0])
        for layer in self.layers:
            z, logdet = layer(z, cond)
            z = torch.nan_to_num(z, nan=0.0, posinf=1e4, neginf=-1e4)
            logdet = torch.nan_to_num(logdet, nan=0.0, posinf=1e4, neginf=-1e4)
            total_logdet = total_logdet + logdet
        return z, total_logdet

    def decode(self, z: torch.Tensor, cond_probs: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.nan_to_num(z.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        cond = self._cond(cond_probs, z.shape[0], z.device)
        x = z
        total_logdet = z.new_zeros(z.shape[0])
        for layer in reversed(self.layers):
            x, logdet = layer.inverse(x, cond)
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
            logdet = torch.nan_to_num(logdet, nan=0.0, posinf=1e4, neginf=-1e4)
            total_logdet = total_logdet + logdet
        return x, total_logdet

    def nll(self, x: torch.Tensor, cond_probs: Optional[torch.Tensor] = None) -> torch.Tensor:
        z, logdet = self.encode(x, cond_probs)
        log_pz = -0.5 * (z.pow(2) + math.log(2 * math.pi)).sum(dim=-1)
        nll = -(log_pz + logdet)
        nll = nll / float(x.shape[-1])
        return torch.nan_to_num(nll, nan=1e4, posinf=1e4, neginf=-1e4)

    def forward(self, x: torch.Tensor, cond_probs: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.nll(x, cond_probs)


class ResidualRectifier(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nan_to_num(x.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        y = x + self.net(x)
        return torch.nan_to_num(y, nan=0.0, posinf=1e4, neginf=-1e4)


class ReliabilityCalibrator(nn.Module):
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, cues: torch.Tensor) -> torch.Tensor:
        return self.net(cues)


@dataclass
class ReliabilityOutputs:
    reliability: torch.Tensor
    cues: torch.Tensor
    energy_a: torch.Tensor          # normalized energy used for reliability
    energy_v: torch.Tensor          # normalized energy used for reliability
    raw_energy_a: torch.Tensor      # raw per-dim flow NLL
    raw_energy_v: torch.Tensor      # raw per-dim flow NLL
    delta_a: torch.Tensor
    delta_v: torch.Tensor
    cons_a: torch.Tensor
    cons_v: torch.Tensor
    uncert_a: torch.Tensor
    uncert_v: torch.Tensor


class FlowReliabilityBundle(nn.Module):
    """
    Flow Normalization + reliability estimation bundle.

    Main changes relative to your previous version:
    1. raw flow NLL is not divided by feature dimension twice;
    2. optional source-domain energy normalization is supported;
    3. analytic reliability can use normalized energy, consistency, uncertainty and rectification magnitude;
    4. calibrator can still be used if it was explicitly trained and enabled.
    """
    def __init__(
        self,
        feat_dim: int,
        n_class: int,
        hidden_dim: int = 512,
        calibrator_hidden: int = 64,
        use_calibrator: bool = False,
        alpha: float = 1.0,
        beta: float = 0.25,
        gamma: float = 0.25,
        eta: float = 0.10,
    ):
        super().__init__()
        self.audio_flow = ConditionalRealNVP(feat_dim, n_class, hidden_dim=hidden_dim)
        self.video_flow = ConditionalRealNVP(feat_dim, n_class, hidden_dim=hidden_dim)
        self.audio_rectifier = ResidualRectifier(feat_dim, hidden_dim=hidden_dim)
        self.video_rectifier = ResidualRectifier(feat_dim, hidden_dim=hidden_dim)
        self.calibrator = ReliabilityCalibrator(hidden_dim=calibrator_hidden) if use_calibrator else None
        self.alpha, self.beta, self.gamma, self.eta = alpha, beta, gamma, eta

        # energy_mu/std order: [audio, video]. If has_energy_stats == 0, raw per-dim NLL is used.
        self.register_buffer("energy_mu", torch.zeros(2))
        self.register_buffer("energy_std", torch.ones(2))
        self.register_buffer("has_energy_stats", torch.zeros((), dtype=torch.uint8))

    def set_energy_stats(self, mu_a: float, std_a: float, mu_v: float, std_v: float) -> None:
        self.energy_mu = torch.tensor([float(mu_a), float(mu_v)], device=self.energy_mu.device)
        self.energy_std = torch.tensor([max(float(std_a), 1e-6), max(float(std_v), 1e-6)], device=self.energy_std.device)
        self.has_energy_stats = torch.ones((), dtype=torch.uint8, device=self.has_energy_stats.device)

    def clear_energy_stats(self) -> None:
        self.energy_mu = torch.zeros(2, device=self.energy_mu.device)
        self.energy_std = torch.ones(2, device=self.energy_std.device)
        self.has_energy_stats = torch.zeros((), dtype=torch.uint8, device=self.has_energy_stats.device)

    def _normalize_energy(self, raw_energy_a: torch.Tensor, raw_energy_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if bool(self.has_energy_stats.item()):
            e_a = (raw_energy_a - self.energy_mu[0]) / self.energy_std[0].clamp_min(1e-6)
            e_v = (raw_energy_v - self.energy_mu[1]) / self.energy_std[1].clamp_min(1e-6)
        else:
            e_a, e_v = raw_energy_a, raw_energy_v
        e_a = torch.nan_to_num(e_a.float(), nan=1e3, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
        e_v = torch.nan_to_num(e_v.float(), nan=1e3, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
        return e_a, e_v

    @staticmethod
    def _sym_kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        p = torch.nan_to_num(p.float(), nan=1e-6, posinf=1.0, neginf=1e-6).clamp_min(1e-6)
        q = torch.nan_to_num(q.float(), nan=1e-6, posinf=1.0, neginf=1e-6).clamp_min(1e-6)
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        kl_pq = (p * (p.log() - q.log())).sum(dim=-1)
        kl_qp = (q * (q.log() - p.log())).sum(dim=-1)
        return 0.5 * (kl_pq + kl_qp)

    def _analytic_reliability(self, cues: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
        e_a, e_v, d_a, d_v, c_a, c_v, u_a, u_v = cues.unbind(dim=-1)
        score_a = -(self.alpha * e_a + self.beta * c_a + self.gamma * u_a + self.eta * d_a)
        score_v = -(self.alpha * e_v + self.beta * c_v + self.gamma * u_v + self.eta * d_v)
        scores = torch.stack([score_a, score_v], dim=-1)
        scores = torch.nan_to_num(scores, nan=0.0, posinf=50.0, neginf=-50.0)
        tau = max(float(tau), 1e-6)
        reliability = torch.softmax(scores / tau, dim=-1)
        reliability = torch.nan_to_num(reliability, nan=0.5, posinf=0.5, neginf=0.5).clamp_min(1e-6)
        return reliability / reliability.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(
        self,
        feat_a: torch.Tensor,
        feat_v: torch.Tensor,
        probs_fused: torch.Tensor,
        probs_audio: torch.Tensor,
        probs_video: torch.Tensor,
        reliability_tau: float = 1.0,
        force_analytic: bool = False,
    ):
        feat_a = torch.nan_to_num(feat_a.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        feat_v = torch.nan_to_num(feat_v.float(), nan=0.0, posinf=1e4, neginf=-1e4)
        probs_fused = torch.nan_to_num(probs_fused.float(), nan=1e-6, posinf=1.0, neginf=1e-6).clamp_min(1e-6)
        probs_audio = torch.nan_to_num(probs_audio.float(), nan=1e-6, posinf=1.0, neginf=1e-6).clamp_min(1e-6)
        probs_video = torch.nan_to_num(probs_video.float(), nan=1e-6, posinf=1.0, neginf=1e-6).clamp_min(1e-6)
        probs_fused = probs_fused / probs_fused.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        probs_audio = probs_audio / probs_audio.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        probs_video = probs_video / probs_video.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # raw_energy_* is already per-dimension NLL from ConditionalRealNVP.nll().
        raw_energy_a = self.audio_flow.nll(feat_a, probs_fused)
        raw_energy_v = self.video_flow.nll(feat_v, probs_fused)
        raw_energy_a = torch.nan_to_num(raw_energy_a, nan=1e3, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
        raw_energy_v = torch.nan_to_num(raw_energy_v, nan=1e3, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)

        energy_a, energy_v = self._normalize_energy(raw_energy_a, raw_energy_v)

        rect_a = self.audio_rectifier(feat_a)
        rect_v = self.video_rectifier(feat_v)
        delta_a = (rect_a - feat_a).pow(2).mean(dim=-1).sqrt().clamp(0.0, 1e4)
        delta_v = (rect_v - feat_v).pow(2).mean(dim=-1).sqrt().clamp(0.0, 1e4)

        cons_a = self._sym_kl(probs_audio, probs_fused).clamp(0.0, 1e4)
        cons_v = self._sym_kl(probs_video, probs_fused).clamp(0.0, 1e4)
        uncert_a = -(probs_audio * probs_audio.log()).sum(dim=-1).clamp(0.0, 1e4)
        uncert_v = -(probs_video * probs_video.log()).sum(dim=-1).clamp(0.0, 1e4)

        cues = torch.stack([energy_a, energy_v, delta_a, delta_v, cons_a, cons_v, uncert_a, uncert_v], dim=-1)
        cues = torch.nan_to_num(cues, nan=0.0, posinf=1e4, neginf=-1e4)

        if (self.calibrator is not None) and (not force_analytic):
            reliability_logits = self.calibrator(cues)
            reliability_logits = torch.nan_to_num(reliability_logits, nan=0.0, posinf=50.0, neginf=-50.0)
            reliability = torch.softmax(reliability_logits / max(float(reliability_tau), 1e-6), dim=-1)
        else:
            reliability = self._analytic_reliability(cues, tau=reliability_tau)

        reliability = torch.nan_to_num(reliability, nan=0.5, posinf=0.5, neginf=0.5).clamp_min(1e-6)
        reliability = reliability / reliability.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        return rect_a, rect_v, ReliabilityOutputs(
            reliability=reliability,
            cues=cues,
            energy_a=energy_a,
            energy_v=energy_v,
            raw_energy_a=raw_energy_a,
            raw_energy_v=raw_energy_v,
            delta_a=delta_a,
            delta_v=delta_v,
            cons_a=cons_a,
            cons_v=cons_v,
            uncert_a=uncert_a,
            uncert_v=uncert_v,
        )

    def freeze(self):
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        return self

    def _try_load_stats_from_payload(self, payload: Dict[str, Any]) -> None:
        stats = payload.get("source_stats", None) or payload.get("energy_stats", None) or payload.get("flow_stats", None)
        if stats is None:
            return
        if isinstance(stats, dict):
            if "energy_mu" in stats and "energy_std" in stats:
                mu = torch.as_tensor(stats["energy_mu"]).float().view(-1)
                std = torch.as_tensor(stats["energy_std"]).float().view(-1)
                if mu.numel() >= 2 and std.numel() >= 2:
                    self.set_energy_stats(mu[0].item(), std[0].item(), mu[1].item(), std[1].item())
                    return
            keys = ["mu_a", "std_a", "mu_v", "std_v"]
            if all(k in stats for k in keys):
                self.set_energy_stats(stats["mu_a"], stats["std_a"], stats["mu_v"], stats["std_v"])
                return

    def load_checkpoint(self, ckpt_path: str, strict: bool = False) -> None:
        state = torch.load(ckpt_path, map_location="cpu")
        if isinstance(state, dict) and "bundle" in state:
            payload = state
            model_state = state["bundle"]
        else:
            payload = state if isinstance(state, dict) else {}
            model_state = state
        self.load_state_dict(model_state, strict=strict)
        if isinstance(payload, dict):
            self._try_load_stats_from_payload(payload)

    def save_checkpoint(self, ckpt_path: str, extra: Optional[Dict] = None) -> None:
        payload = {
            "bundle": self.state_dict(),
            "energy_stats": {
                "energy_mu": self.energy_mu.detach().cpu(),
                "energy_std": self.energy_std.detach().cpu(),
                "has_energy_stats": bool(self.has_energy_stats.item()),
            },
        }
        if extra:
            payload.update(extra)
        torch.save(payload, ckpt_path)


def make_one_hot(labels: torch.Tensor, n_class: int) -> torch.Tensor:
    return F.one_hot(labels, num_classes=n_class).float()


__all__ = [
    "ConditionalRealNVP",
    "ResidualRectifier",
    "ReliabilityCalibrator",
    "FlowReliabilityBundle",
    "ReliabilityOutputs",
    "make_one_hot",
]
