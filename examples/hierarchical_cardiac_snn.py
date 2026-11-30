"""
Multi-Timescale Pacemaker Cardiac Spiking Neural Network
========================================================
Implements Daniel's original Pacemaker Cardiac Neurons across three timescales:
  - Every cardiac neuron holds a charge `v` starting at 0 and fires a spike when `v >= 1.0`.
  - On every time step, each neuron automatically adds its own preset pacemaker drip
    (`auto_drip`) — so even with zero external input, each neuron keeps filling and
    firing at its own natural rate.
  - Incoming input and signals from other neurons also add (or subtract) charge,
    speeding up the rate, slowing it down, or creating irregular patterns.
  - Three banks use different preset drip ranges:
      * Slow bank   : fires every ~64..192 steps on its own
      * Medium bank : fires every  ~8..24  steps on its own (also receives spikes from Slow)
      * Fast bank   : fires every  ~2..5   steps on its own (also receives spikes from Medium)
  - A sparse Top-K spiking layer lets only the top 24 of 256 matching neurons fire.
  - MaskedAdamW updates and slightly shrinks only weights that received a non-zero error signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Surrogate Spike Function (hard step forward, smooth slope backward)
# ==============================================================================
class SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, charge: torch.Tensor, threshold: float = 1.0) -> torch.Tensor:
        ctx.save_for_backward(charge - threshold)
        return (charge >= threshold).to(charge.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (shifted,) = ctx.saved_tensors
        surrogate = 1.0 / (1.0 + 10.0 * shifted.abs()).pow(2)
        return grad_output * surrogate, None


# ==============================================================================
# 1. Input Encoder (Letter / Frame -> 128 normalized numbers)
# ==============================================================================
class SynapticInputEncoder(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 128, dropout: float = 0.05):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.drop(self.norm(self.embedding(token_ids)))


# ==============================================================================
# 2. Pacemaker Cardiac Neuron Layer (Daniel's Original Invention)
# ==============================================================================
@dataclass
class PacemakerConfig:
    name: str
    n_neurons: int = 32
    min_period: float = 2.0
    max_period: float = 5.0
    threshold: float = 1.0
    input_scale: float = 0.25
    other_scale: float = 0.25
    tick_every: int = 1


class PacemakerCardiacLayer(nn.Module):
    """
    Each neuron adds a preset automatic drip (`auto_drip = threshold / period`)
    every `tick_every` steps, plus learned nudges from the current input and
    other neurons. When charge reaches `threshold`, it fires a spike (1) and resets.
    """

    def __init__(self, d_in: int, cfg: PacemakerConfig, d_other: int = 0):
        super().__init__()
        self.cfg = cfg
        self.n_neurons = cfg.n_neurons

        # Preset per-neuron automatic drip rates spread across [min_period, max_period]
        periods = torch.logspace(
            math.log10(cfg.min_period),
            math.log10(cfg.max_period),
            cfg.n_neurons,
        )
        # Positive learnable drip (anchored near preset rate; stays strictly positive)
        base_drip = (cfg.threshold * cfg.tick_every) / periods
        self.register_buffer("preset_drip", base_drip)
        self.drip_adjust = nn.Parameter(torch.zeros(cfg.n_neurons))

        # External input & signals from other neurons (can speed up or delay beats)
        self.from_input = nn.Linear(d_in, cfg.n_neurons)
        self.from_other = nn.Linear(d_other, cfg.n_neurons) if d_other > 0 else None
        self.to_model = nn.Linear(cfg.n_neurons, d_in)

    def init_charge(self, batch_size: int, device: torch.device) -> torch.Tensor:
        # Stagger starting charge across [0, 0.85) so neurons do not all fire in lockstep
        stagger = torch.linspace(0.0, 0.85, self.n_neurons, device=device)
        return stagger.unsqueeze(0).expand(batch_size, -1).clone()

    def step(
        self,
        x_t: torch.Tensor,
        charge: torch.Tensor,
        step_idx: int,
        other_spikes: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Preset automatic pacemaker drip (added every tick_every steps)
        drip = self.preset_drip * (0.5 + torch.sigmoid(self.drip_adjust))
        if step_idx % self.cfg.tick_every == 0:
            auto_add = drip.unsqueeze(0)
        else:
            auto_add = torch.zeros_like(charge)

        # 2. Extra nudges from current input & other neurons (speed up or delay next beat)
        ext_add = self.cfg.input_scale * torch.tanh(self.from_input(x_t))
        if other_spikes is not None and self.from_other is not None:
            ext_add = ext_add + self.cfg.other_scale * torch.tanh(self.from_other(other_spikes))

        # 3. Accumulate charge (clamped >= 0), fire spike at threshold, soft-reset
        next_charge = torch.clamp(charge + auto_add + ext_add, min=0.0)
        spikes = SurrogateSpike.apply(next_charge, self.cfg.threshold)
        next_charge = torch.clamp(next_charge - self.cfg.threshold * spikes, min=0.0, max=2.0)

        # Output carries both firing spikes and subtle charge state to downstream layers
        out = self.to_model(spikes)
        return out, next_charge, spikes


# ==============================================================================
# 3. Sparse Top-K Spiking Layer (Top 24 of 256 Matching Neurons Fire)
# ==============================================================================
class CosineTopKSpikingCortex(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        n_neurons: int = 256,
        top_k: int = 24,
        leak_beta: float = 0.85,
        threshold: float = 0.35,
    ):
        super().__init__()
        self.n_neurons = n_neurons
        self.top_k = min(top_k, n_neurons)
        self.leak_beta = leak_beta
        self.threshold = threshold

        self.encoder_weight = nn.Parameter(torch.randn(n_neurons, d_model) * 0.08)
        self.bias = nn.Parameter(torch.zeros(n_neurons))
        self.decoder = nn.Linear(n_neurons, d_model)

    def init_charge(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.n_neurons, device=device)

    def step(
        self,
        fused_drive: torch.Tensor,
        charge: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = F.normalize(fused_drive, dim=-1, eps=1e-6)
        w_norm = F.normalize(self.encoder_weight, dim=-1, eps=1e-6)
        match_score = F.linear(x_norm, w_norm, self.bias)

        v = self.leak_beta * charge + match_score
        _, topk_idx = torch.topk(v, k=self.top_k, dim=-1)
        k_mask = torch.zeros_like(v).scatter_(-1, topk_idx, 1.0)
        raw_spikes = SurrogateSpike.apply(v, self.threshold)
        sparse_activity = (F.relu(v) * k_mask) * (0.5 + 0.5 * raw_spikes)

        v_next = v - self.threshold * (raw_spikes * k_mask)
        return self.decoder(sparse_activity), v_next, sparse_activity


# ==============================================================================
# 4. Output Head (Score Every Possible Next Letter)
# ==============================================================================
class HierarchicalReadoutHead(nn.Module):
    def __init__(self, d_model: int = 128, vocab_size: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, cortex_seq: torch.Tensor, fast_seq: torch.Tensor) -> torch.Tensor:
        blend = torch.sigmoid(self.gate(torch.cat([cortex_seq, fast_seq], dim=-1)))
        return self.lm_head(self.norm(cortex_seq + blend * fast_seq))


# ==============================================================================
# 5. Full Multi-Timescale Pacemaker Cardiac SNN
# ==============================================================================
class HierarchicalCardiacSNN(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 128,
        n_pacemakers: int = 32,
        n_cortex_neurons: int = 256,
        top_k: int = 24,
    ):
        super().__init__()
        self.input_encoder = SynapticInputEncoder(vocab_size=vocab_size, d_model=d_model)

        self.slow_bank = PacemakerCardiacLayer(
            d_in=d_model,
            cfg=PacemakerConfig(
                name="slow_pacemakers",
                n_neurons=n_pacemakers,
                min_period=64.0,
                max_period=192.0,
                tick_every=4,
            ),
            d_other=0,
        )
        self.medium_bank = PacemakerCardiacLayer(
            d_in=d_model,
            cfg=PacemakerConfig(
                name="medium_pacemakers",
                n_neurons=n_pacemakers,
                min_period=8.0,
                max_period=24.0,
                tick_every=1,
            ),
            d_other=n_pacemakers,
        )
        self.fast_bank = PacemakerCardiacLayer(
            d_in=d_model,
            cfg=PacemakerConfig(
                name="fast_pacemakers",
                n_neurons=n_pacemakers,
                min_period=2.0,
                max_period=5.0,
                tick_every=1,
            ),
            d_other=n_pacemakers,
        )

        self.fusion = nn.Linear(d_model * 4, d_model)
        self.cortex = CosineTopKSpikingCortex(
            d_model=d_model,
            n_neurons=n_cortex_neurons,
            top_k=top_k,
        )
        self.readout = HierarchicalReadoutHead(d_model=d_model, vocab_size=vocab_size)

    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T = token_ids.shape
        device = token_ids.device

        drive = self.input_encoder(token_ids)
        slow_c = self.slow_bank.init_charge(B, device)
        med_c = self.medium_bank.init_charge(B, device)
        fast_c = self.fast_bank.init_charge(B, device)
        cortex_c = self.cortex.init_charge(B, device)

        cortex_outs: List[torch.Tensor] = []
        fast_outs: List[torch.Tensor] = []
        cortex_active: List[torch.Tensor] = []
        fast_rates: List[torch.Tensor] = []

        for t in range(T):
            x_t = drive[:, t, :]
            slow_out, slow_c, slow_sp = self.slow_bank.step(x_t, slow_c, t)
            med_out, med_c, med_sp = self.medium_bank.step(x_t, med_c, t, other_spikes=slow_sp)
            fast_out, fast_c, fast_sp = self.fast_bank.step(x_t, fast_c, t, other_spikes=med_sp)

            fused = self.fusion(torch.cat([x_t, fast_out, med_out, slow_out], dim=-1))
            c_out, cortex_c, c_sp = self.cortex.step(fused, cortex_c)

            cortex_outs.append(c_out)
            fast_outs.append(fast_out)
            cortex_active.append((c_sp > 0).float().mean())
            fast_rates.append(fast_sp.mean())

        logits = self.readout(torch.stack(cortex_outs, dim=1), torch.stack(fast_outs, dim=1))
        return logits, {
            "cortex_active_frac": torch.stack(cortex_active).mean(),
            "fast_fire_rate": torch.stack(fast_rates).mean(),
        }


# ==============================================================================
# 6. MaskedAdamW (Update & Shrink Only Weights With an Error Signal)
# ==============================================================================
class MaskedAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        grad_mask_thresh: float = 1e-6,
    ):
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            grad_mask_thresh=grad_mask_thresh,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            thresh = group["grad_mask_thresh"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                mask = (grad.abs() > thresh).to(p.dtype)
                if mask.sum() == 0:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                step_t = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                step_t.add_(mask)
                exp_avg.copy_(torch.where(mask > 0, beta1 * exp_avg + (1.0 - beta1) * grad, exp_avg))
                exp_avg_sq.copy_(torch.where(mask > 0, beta2 * exp_avg_sq + (1.0 - beta2) * grad * grad, exp_avg_sq))

                safe_step = torch.clamp(step_t, min=1.0)
                bias_c1 = 1.0 - beta1 ** safe_step
                bias_c2 = 1.0 - beta2 ** safe_step
                denom = (exp_avg_sq.sqrt() / bias_c2.sqrt()).add_(eps)
                step_size = lr / bias_c1

                updated = p * (1.0 - lr * wd) - step_size * (exp_avg / denom)
                p.copy_(torch.where(mask > 0, updated, p))
        return loss


if __name__ == "__main__":
    torch.manual_seed(42)
    model = HierarchicalCardiacSNN(vocab_size=128, d_model=64, n_pacemakers=16, n_cortex_neurons=128, top_k=16)
    opt = MaskedAdamW(model.parameters(), lr=3e-3, grad_mask_thresh=1e-6)
    tokens = torch.randint(0, 128, (2, 32))
    logits, stats = model(tokens)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 128), tokens[:, 1:].reshape(-1))
    loss.backward()
    opt.step()

    # Also test silence: preset pacemaker drips still fire on their own with zero input!
    with torch.no_grad():
        c = model.fast_bank.init_charge(1, tokens.device)
        silent_x = torch.zeros(1, 64)
        silent_spikes = 0.0
        for t in range(20):
            _, c, sp = model.fast_bank.step(silent_x, c, t)
            silent_spikes += sp.sum().item()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"OK | params={n_params:,} | logits={tuple(logits.shape)} | loss={loss.item():.4f} | "
        f"cortex_active={stats['cortex_active_frac'].item():.3f} | "
        f"fast_fire_rate={stats['fast_fire_rate'].item():.3f} | "
        f"silent_20step_spikes={int(silent_spikes)} | nan={torch.isnan(logits).any().item()}"
    )
