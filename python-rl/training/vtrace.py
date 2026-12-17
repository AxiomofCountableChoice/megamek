"""
Canonical Exact Macro-Level IMPALA V-Trace Objective (ARCHITECTURE.md §3.1–3.3).

Shared across both synchronous `rust-sim` learners (`training/rl_loops.py`) and
asynchronous multi-worker learners (`impala_master.py`).

Design invariants:
  - Importance ratios are computed strictly at the MACRO turn boundary:
      log_rho_t = sum_{j=1}^{L_t} (log pi(u_{t,j} | ...) - log mu(u_{t,j} | ...))
    preventing micro-step ratio collapse across variable-depth ActionTree turns.
  - Pure 1-Pass IMPALA V-Trace (`ppo_clip = 0.0`, default) preserves the exact Espeholt et al.
    (2018) contraction mapping to V^{pi_{rho_bar}} under asynchronous worker lag.
  - Opt-in Macro-Level PPO clipping (`ppo_clip > 0.0`, typically paired with Schulman k3
    `target_kl` early stopping) is available strictly for synchronous multi-epoch rollouts
    (`--vtrace-epochs > 1`) where re-using a single batch changes the trust region.
  - Single lean scalar `AttentionPooledCritic` trained with standard MSE against `v_t`.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch


def compute_macro_vtrace(
    pi_log_probs: torch.Tensor,
    mu_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    v_preds: torch.Tensor,
    v_boot_preds: torch.Tensor,
    gamma: float = 0.99,
    clip_rho_threshold: float = 1.0,
    clip_c_threshold: float = 1.0,
    trace_lambda: float = 1.0,
    ppo_clip: float = 0.0,
    entropy: Optional[torch.Tensor] = None,
    entropy_coef: float = 0.01,
    critic_coef: float = 0.5,
    normalize_adv: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Compute Exact Macro-Level IMPALA V-Trace loss and diagnostics over a chunk `(T, N)`:
      - `pi_log_probs`: `(T, N)` sum of current-policy log-probs over each turn's ActionTree path (grad)
      - `mu_log_probs`: `(T, N)` behavior-policy log-probs recorded at rollout time (no grad)
      - `rewards`:      `(T, N)` zero-sum policy-side rewards
      - `dones`:        `(T, N)` float `{0.0, 1.0}` episode-termination flags
      - `v_preds`:      `(T, N)` scalar Critic predictions for states `g_0 .. g_{T-1}` (grad)
      - `v_boot_preds`: `(N,)` scalar Critic predictions for bootstrap state `g_T` (no grad)
    """
    T, N = v_preds.shape
    device = v_preds.device

    discounts = gamma * (1.0 - dones.float())  # (T, N)

    with torch.no_grad():
        log_rhos = torch.clamp(pi_log_probs.detach() - mu_log_probs.detach(), -20.0, 20.0)
        rhos = torch.exp(log_rhos)
        rho_bar = torch.clamp(rhos, max=clip_rho_threshold)  # (T, N)
        c_bar = float(trace_lambda) * torch.clamp(rhos, max=clip_c_threshold)  # (T, N)

        v_det = v_preds.detach()  # (T, N)
        v_boot_det = v_boot_preds.detach()  # (N,)
        v_next_all = torch.cat([v_det[1:], v_boot_det.unsqueeze(0)], dim=0)  # (T, N)

        # Exact backward V-Trace recursion: v_t = V(g_t) + delta_t + gamma * c_bar_t * (v_{t+1} - V(g_{t+1}))
        deltas = rho_bar * (rewards + discounts * v_next_all - v_det)  # (T, N)

        v_targets = torch.zeros_like(v_det)
        next_vs_minus_v = torch.zeros((N,), device=device, dtype=v_det.dtype)
        for t in range(T - 1, -1, -1):
            vs_minus_v = deltas[t] + discounts[t] * c_bar[t] * next_vs_minus_v
            v_targets[t] = v_det[t] + vs_minus_v
            next_vs_minus_v = vs_minus_v

        v_target_next = torch.cat([v_targets[1:], v_boot_det.unsqueeze(0)], dim=0)  # (T, N)
        advantages = rewards + discounts * v_target_next - v_det  # (T, N)
        if normalize_adv and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)

    # Actor Policy Gradient Loss: Pure 1-Pass IMPALA V-Trace (default) or opt-in Macro-PPO clip
    if ppo_clip > 0.0:
        ratios = torch.exp(torch.clamp(pi_log_probs - mu_log_probs.detach(), -10.0, 10.0))
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1.0 - ppo_clip, 1.0 + ppo_clip) * advantages
        actor_loss = -torch.minimum(surr1, surr2).mean()
    else:
        actor_loss = -(rho_bar * pi_log_probs * advantages).mean()

    # Standard Scalar MSE Critic Loss against exact V-Trace targets
    critic_loss = ((v_preds - v_targets) ** 2).mean()

    # Entropy Regularization
    if entropy is not None:
        entropy_mean = entropy.mean()
        entropy_loss = -entropy_coef * entropy_mean
    else:
        entropy_mean = torch.tensor(0.0, device=device)
        entropy_loss = torch.tensor(0.0, device=device)

    total_rl_loss = actor_loss + critic_coef * critic_loss + entropy_loss

    # Diagnostics (`VTrace/Rho_Mean`, `VTrace/Rho_P10`, exact Schulman k3 KL)
    rhos_flat = rhos.reshape(-1)
    rho_p10 = (
        torch.quantile(rhos_flat, 0.10)
        if rhos_flat.numel() > 0
        else torch.tensor(1.0, device=device)
    )
    approx_kl = ((rhos - 1.0) - log_rhos).mean()

    return {
        "total_rl_loss": total_rl_loss,
        "actor_loss": actor_loss,
        "critic_loss": critic_loss,
        "entropy_loss": entropy_loss,
        "entropy_mean": entropy_mean,
        "rho_mean": rhos.mean(),
        "rho_p10": rho_p10,
        "approx_kl": approx_kl,
        "v_targets": v_targets,
        "advantages": advantages,
    }
