"""Controlled SFT vs. GRPO (Reward Hacking) vs. Dr.GRPO-Balanced vs. Verifiable-DPO study."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

from ix.eval.action_metrics import MetricConfig, evaluate, from_confusion
from ix.eval.statistics import exact_mcnemar
from ix.obs.runtime import ROOT, atomic_json, sha256
from ix.train.action_probe import adjust_logits, fit_scaler, quick_f1
from ix.train.temporal_heads import HEADS, feature_matrix, make_head, split_clips

OUT = ROOT / 'outputs/v4_p2a'


@dataclass(frozen=True)
class RLStudyConfig:
    seed: int = 42
    batch_size: int = 128
    sft_epochs: int = 60
    sft_patience: int = 12
    sft_lr: float = 0.001
    rl_epochs: int = 35
    rl_lr: float = 0.0005
    weight_decay: float = 0.01
    group_size: int = 8
    ppo_epochs: int = 2
    clip_eps: float = 0.2
    unweighted_kl_beta: float = 0.005
    balanced_kl_betas: tuple[float, ...] = (0.05, 0.15)
    dpo_betas: tuple[float, ...] = (0.1, 0.3, 0.5)
    max_class_weight: float = 4.0


def inverse_frequency_weights(labels: np.ndarray, classes: int = 6,
                              max_weight: float = 4.0) -> np.ndarray:
    """Compute bounded train-only inverse-frequency class weights summing to `classes`."""
    counts = np.bincount(labels, minlength=classes).astype('float64')
    if np.any(counts <= 0):
        raise ValueError('all_classes_must_be_present_in_train')
    prior = counts / counts.sum()
    raw = np.clip(1.0 / (classes * prior), 0.25, max_weight)
    return (raw * (classes / raw.sum())).astype('float32')


def group_relative_advantages(rewards: np.ndarray, normalize_std: bool = True,
                              eps: float = 1e-8) -> np.ndarray:
    """Compute per-prompt GRPO advantages; supports Dr.GRPO variance-free mode."""
    value = np.asarray(rewards, dtype='float64')
    if value.ndim != 2 or value.shape[1] < 2:
        raise ValueError('group_rewards_must_be_2d_with_at_least_2_samples')
    centered = value - value.mean(axis=1, keepdims=True)
    if not normalize_std:
        return centered.astype('float32')
    std = value.std(axis=1, keepdims=True)
    return np.where(std > eps, centered / (std + eps), 0.0).astype('float32')


def detect_reward_hacking(trajectory: list[dict[str, Any]], baseline_class5_share: float,
                          baseline_f1: float) -> dict[str, Any]:
    """Quantify majority-class collapse relative to the SFT reference policy."""
    if not trajectory:
        raise ValueError('empty_rl_trajectory')
    peak_share = max(row['dev_class5_share'] for row in trajectory)
    final_row = trajectory[-1]
    min_f1 = min(row['dev_macro_f1'] for row in trajectory)
    share_delta = peak_share - baseline_class5_share
    f1_drop = baseline_f1 - final_row['dev_macro_f1']
    return {
        'baseline_class5_share': baseline_class5_share,
        'peak_class5_share': peak_share,
        'final_class5_share': final_row['dev_class5_share'],
        'class5_share_surge_pp': share_delta * 100.0,
        'final_macro_f1_delta_pp': (final_row['dev_macro_f1'] - baseline_f1) * 100.0,
        'worst_macro_f1_drop_pp': (baseline_f1 - min_f1) * 100.0,
        'majority_collapse_observed': bool(share_delta >= 0.05 and f1_drop >= 0.02),
    }


def paired_video_delta(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                       videos: np.ndarray, config: MetricConfig = MetricConfig()
                       ) -> dict[str, Any]:
    """Paired video-cluster bootstrap Macro-F1 delta (B - A) plus exact McNemar p."""
    unique = np.unique(videos)
    cm_a = np.stack([np.bincount(
        y[videos == v] * config.classes + pred_a[videos == v], minlength=config.classes**2
    ).reshape(config.classes, config.classes) for v in unique])
    cm_b = np.stack([np.bincount(
        y[videos == v] * config.classes + pred_b[videos == v], minlength=config.classes**2
    ).reshape(config.classes, config.classes) for v in unique])
    f1_a = from_confusion(cm_a.sum(0))['macro_f1']
    f1_b = from_confusion(cm_b.sum(0))['macro_f1']
    rng = np.random.default_rng(config.seed)
    deltas = []
    for _ in range(config.bootstrap_samples):
        idx = rng.integers(0, len(unique), len(unique))
        da = from_confusion(cm_a[idx].sum(0))['macro_f1']
        db = from_confusion(cm_b[idx].sum(0))['macro_f1']
        deltas.append(db - da)
    ok_a = pred_a == y
    ok_b = pred_b == y
    b_wins = int(np.sum((~ok_a) & ok_b))
    a_wins = int(np.sum(ok_a & (~ok_b)))
    return {
        'f1_a': f1_a,
        'f1_b': f1_b,
        'delta_f1_b_minus_a': f1_b - f1_a,
        'delta_f1_ci95': np.percentile(deltas, [2.5, 97.5]).tolist(),
        'b_wins_a_fails': b_wins,
        'a_wins_b_fails': a_wins,
        'mcnemar_exact_p': exact_mcnemar(a_wins, b_wins),
    }


def _policy_metrics(model: Any, ref_logits: Any, dev_x: Any, dev_y: np.ndarray
                    ) -> dict[str, Any]:
    import torch
    from torch.nn import functional as F

    model.eval()
    with torch.inference_mode():
        logits = model(dev_x)
        log_p = F.log_softmax(logits, dim=-1)
        probs = log_p.exp()
        log_ref = F.log_softmax(ref_logits, dim=-1)
        entropy = float(-(probs * log_p).sum(dim=-1).mean().item())
        kl = float((probs * (log_p - log_ref)).sum(dim=-1).mean().item())
        preds = logits.argmax(dim=-1).cpu().numpy()
    matrix = np.bincount(dev_y * 6 + preds, minlength=36).reshape(6, 6)
    summary = from_confusion(matrix)
    return {
        'dev_macro_f1': summary['macro_f1'],
        'dev_balanced_accuracy': summary['balanced_accuracy'],
        'dev_accuracy': summary['accuracy'],
        'dev_class5_share': summary['prediction_proportions'][5],
        'dev_entropy': entropy,
        'dev_kl_from_ref': kl,
    }


def _train_sft_reference(train_x: np.ndarray, train_y: np.ndarray, dev_x: np.ndarray,
                         dev_y: np.ndarray, config: RLStudyConfig,
                         balanced: bool = False) -> tuple[dict[str, Any], dict[str, Any], float]:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    model = make_head(HEADS[0], train_x.shape[1], 8).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=config.sft_lr,
                            weight_decay=config.weight_decay)
    tx = torch.from_numpy(train_x).cuda()
    ty = torch.from_numpy(train_y).cuda()
    dx = torch.from_numpy(dev_x).cuda()
    prior = np.bincount(train_y, minlength=6).astype('float32')
    prior /= prior.sum()
    weight = torch.from_numpy(1.0 / (6.0 * prior)).cuda() if balanced else None
    best_score = -1.0
    best_tau = 0.0
    best_state: dict[str, Any] = {}
    last_improved = 0
    taus = (0.0, 0.5, 1.0) if balanced else (0.0,)
    for epoch in range(config.sft_epochs):
        model.train()
        order = torch.randperm(len(train_y), device='cuda')
        for idx in order.split(config.batch_size):
            aug = F.dropout(tx[idx], p=0.1, training=True)
            aug = aug + torch.randn_like(aug) * 0.02
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(aug), ty[idx], weight=weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.inference_mode():
            logits = model(dx).cpu().numpy()
        improved = False
        for tau in taus:
            val = quick_f1(dev_y, adjust_logits(logits, prior, tau).argmax(1))
            if val > best_score:
                best_score = val
                best_tau = tau
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                improved = True
        if improved:
            last_improved = epoch
        if epoch - last_improved >= config.sft_patience:
            break
    info = {'dev_macro_f1': best_score, 'tau': best_tau, 'epochs_run': epoch + 1}
    del model, opt, tx, ty, dx
    torch.cuda.empty_cache()
    return best_state, info, best_tau


def _train_grpo(ref_state: dict[str, Any], train_x: np.ndarray, train_y: np.ndarray,
                dev_x: np.ndarray, dev_y: np.ndarray, config: RLStudyConfig,
                weighted: bool, kl_beta: float) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(config.seed + (101 if weighted else 7))
    torch.cuda.manual_seed_all(config.seed + (101 if weighted else 7))
    ref_model = make_head(HEADS[0], train_x.shape[1], 8).cuda().eval()
    ref_model.load_state_dict(ref_state)
    policy = make_head(HEADS[0], train_x.shape[1], 8).cuda()
    policy.load_state_dict(ref_state)
    opt = torch.optim.AdamW(policy.parameters(), lr=config.rl_lr,
                            weight_decay=config.weight_decay)
    tx = torch.from_numpy(train_x).cuda()
    ty = torch.from_numpy(train_y).cuda()
    dx = torch.from_numpy(dev_x).cuda()
    class_weights = torch.from_numpy(
        inverse_frequency_weights(train_y, 6, config.max_class_weight)
    ).cuda()
    with torch.no_grad():
        ref_dev_logits = ref_model(dx)
        ref_train_logp = F.log_softmax(ref_model(tx), dim=-1)

    trajectory = [_policy_metrics(policy, ref_dev_logits, dx, dev_y) | {'epoch': 0,
                                                                        'clip_fraction': 0.0}]
    best_f1 = trajectory[0]['dev_macro_f1']
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    best_epoch = 0

    for epoch in range(1, config.rl_epochs + 1):
        order = torch.randperm(len(train_y), device='cuda')
        clips = []
        for idx in order.split(config.batch_size):
            bx, by = tx[idx], ty[idx]
            policy.eval()
            with torch.no_grad():
                old_logp_all = F.log_softmax(policy(bx), dim=-1)
                old_probs = old_logp_all.exp()
                actions = torch.multinomial(old_probs, config.group_size, replacement=True)
                old_logp = old_logp_all.gather(1, actions)
                correct = (actions == by.unsqueeze(1)).float()
                if weighted:
                    # Dr.GRPO-style weighted mean-centered advantage prevents std cancellation.
                    centered = correct - correct.mean(dim=1, keepdim=True)
                    adv = centered * class_weights[by].unsqueeze(1)
                else:
                    centered = correct - correct.mean(dim=1, keepdim=True)
                    std = correct.std(dim=1, unbiased=False, keepdim=True)
                    zeros = torch.zeros_like(centered)
                    adv = torch.where(std > 1e-8, centered / (std + 1e-8), zeros)
            ref_lp = ref_train_logp[idx]
            for _ in range(config.ppo_epochs):
                policy.train()
                opt.zero_grad(set_to_none=True)
                new_logp_all = F.log_softmax(policy(bx), dim=-1)
                new_logp = new_logp_all.gather(1, actions)
                ratio = (new_logp - old_logp).exp()
                clipped = ratio.clamp(1.0 - config.clip_eps, 1.0 + config.clip_eps)
                surr = -torch.minimum(ratio * adv, clipped * adv).mean()
                probs = new_logp_all.exp()
                kl = (probs * (new_logp_all - ref_lp)).sum(dim=-1).mean()
                loss = surr + kl_beta * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                clips.append(float(((ratio - 1.0).abs() > config.clip_eps).float().mean().item()))
        row = _policy_metrics(policy, ref_dev_logits, dx, dev_y)
        row.update(epoch=epoch, clip_fraction=float(np.mean(clips)) if clips else 0.0)
        trajectory.append(row)
        if row['dev_macro_f1'] > best_f1:
            best_f1 = row['dev_macro_f1']
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    final_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    chosen_state = best_state if weighted else final_state
    meta = {
        'weighted': weighted, 'kl_beta': kl_beta, 'best_dev_macro_f1': best_f1,
        'best_epoch': best_epoch, 'final_dev_macro_f1': trajectory[-1]['dev_macro_f1'],
        'trajectory': trajectory,
    }
    del ref_model, policy, opt, tx, ty, dx
    torch.cuda.empty_cache()
    return chosen_state, meta


def _train_verifiable_dpo(ref_state: dict[str, Any], train_x: np.ndarray, train_y: np.ndarray,
                          dev_x: np.ndarray, dev_y: np.ndarray, config: RLStudyConfig,
                          beta: float) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(config.seed + 303)
    torch.cuda.manual_seed_all(config.seed + 303)
    ref_model = make_head(HEADS[0], train_x.shape[1], 8).cuda().eval()
    ref_model.load_state_dict(ref_state)
    policy = make_head(HEADS[0], train_x.shape[1], 8).cuda()
    policy.load_state_dict(ref_state)
    opt = torch.optim.AdamW(policy.parameters(), lr=config.rl_lr,
                            weight_decay=config.weight_decay)
    tx = torch.from_numpy(train_x).cuda()
    ty = torch.from_numpy(train_y).cuda()
    dx = torch.from_numpy(dev_x).cuda()
    class_weights = torch.from_numpy(
        inverse_frequency_weights(train_y, 6, config.max_class_weight)
    ).cuda()
    with torch.no_grad():
        ref_dev_logits = ref_model(dx)
        ref_train_logp = F.log_softmax(ref_model(tx), dim=-1)
        ref_probs = ref_train_logp.exp().clone()
        ref_probs.scatter_(1, ty.unsqueeze(1), 0.0)
        ref_probs = ref_probs / ref_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    trajectory = [_policy_metrics(policy, ref_dev_logits, dx, dev_y) | {'epoch': 0}]
    best_f1 = trajectory[0]['dev_macro_f1']
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    best_epoch = 0

    for epoch in range(1, config.rl_epochs + 1):
        order = torch.randperm(len(train_y), device='cuda')
        for idx in order.split(config.batch_size):
            bx, by = tx[idx], ty[idx]
            neg = torch.multinomial(ref_probs[idx], 1).squeeze(1)
            policy.train()
            opt.zero_grad(set_to_none=True)
            lp = F.log_softmax(policy(bx), dim=-1)
            rlp = ref_train_logp[idx]
            pos_margin = lp.gather(1, by.unsqueeze(1)).squeeze(1) - \
                rlp.gather(1, by.unsqueeze(1)).squeeze(1)
            neg_margin = lp.gather(1, neg.unsqueeze(1)).squeeze(1) - \
                rlp.gather(1, neg.unsqueeze(1)).squeeze(1)
            per_sample = -F.logsigmoid(beta * (pos_margin - neg_margin))
            loss = (per_sample * class_weights[by]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        row = _policy_metrics(policy, ref_dev_logits, dx, dev_y)
        row['epoch'] = epoch
        trajectory.append(row)
        if row['dev_macro_f1'] > best_f1:
            best_f1 = row['dev_macro_f1']
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    meta = {
        'beta': beta, 'best_dev_macro_f1': best_f1, 'best_epoch': best_epoch,
        'final_dev_macro_f1': trajectory[-1]['dev_macro_f1'], 'trajectory': trajectory,
    }
    del ref_model, policy, opt, tx, ty, dx
    torch.cuda.empty_cache()
    return best_state, meta


def _predict(state: dict[str, Any], x: np.ndarray, prior: np.ndarray,
             tau: float = 0.0) -> np.ndarray:
    import torch

    model = make_head(HEADS[0], x.shape[1], 8).cuda().eval()
    model.load_state_dict(state)
    with torch.inference_mode():
        logits = model(torch.from_numpy(x).cuda()).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return adjust_logits(logits, prior, tau).argmax(1)


def run_study(config: RLStudyConfig = RLStudyConfig()) -> dict[str, Any]:
    """Run all 5 arms strictly on cluster_train/dev, then evaluate ONCE on cluster_test."""
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    data = split_clips('cluster')
    raw_train = feature_matrix(data['train'], 'trgb8', HEADS[0])
    raw_dev = feature_matrix(data['dev'], 'trgb8', HEADS[0])
    raw_test = feature_matrix(data['test'], 'trgb8', HEADS[0])
    mean, scale = fit_scaler(raw_train)
    train_x = ((raw_train - mean) / scale).astype('float32')
    dev_x = ((raw_dev - mean) / scale).astype('float32')
    test_x = ((raw_test - mean) / scale).astype('float32')

    train_y = np.array([clip.label for clip in data['train']])
    dev_y = np.array([clip.label for clip in data['dev']])
    test_y = np.array([clip.label for clip in data['test']])
    test_videos = np.array([clip.video_id for clip in data['test']])
    test_lengths = np.array([clip.length for clip in data['test']])
    prior = np.bincount(train_y, minlength=6).astype('float32')
    prior /= prior.sum()

    sft_std_state, sft_std_info, _ = _train_sft_reference(
        train_x, train_y, dev_x, dev_y, config, balanced=False,
    )
    sft_bal_state, sft_bal_info, sft_bal_tau = _train_sft_reference(
        train_x, train_y, dev_x, dev_y, config, balanced=True,
    )
    grpo_unw_state, grpo_unw_meta = _train_grpo(
        sft_std_state, train_x, train_y, dev_x, dev_y, config,
        weighted=False, kl_beta=config.unweighted_kl_beta,
    )

    bal_candidates = []
    best_grpo_bal_state: dict[str, Any] = {}
    best_grpo_bal_meta: dict[str, Any] = {'best_dev_macro_f1': -1.0}
    for beta in config.balanced_kl_betas:
        st, mt = _train_grpo(sft_std_state, train_x, train_y, dev_x, dev_y,
                             config, weighted=True, kl_beta=beta)
        bal_candidates.append({'kl_beta': beta, 'best_dev_macro_f1': mt['best_dev_macro_f1'],
                               'best_epoch': mt['best_epoch']})
        if mt['best_dev_macro_f1'] > best_grpo_bal_meta['best_dev_macro_f1']:
            best_grpo_bal_state, best_grpo_bal_meta = st, mt

    dpo_candidates = []
    best_dpo_state: dict[str, Any] = {}
    best_dpo_meta: dict[str, Any] = {'best_dev_macro_f1': -1.0}
    for beta in config.dpo_betas:
        st, mt = _train_verifiable_dpo(sft_std_state, train_x, train_y, dev_x, dev_y,
                                       config, beta=beta)
        dpo_candidates.append({'beta': beta, 'best_dev_macro_f1': mt['best_dev_macro_f1'],
                               'best_epoch': mt['best_epoch']})
        if mt['best_dev_macro_f1'] > best_dpo_meta['best_dev_macro_f1']:
            best_dpo_state, best_dpo_meta = st, mt

    arms = {
        'sft_standard': (sft_std_state, 0.0),
        'sft_balanced_tau': (sft_bal_state, sft_bal_tau),
        'grpo_unweighted': (grpo_unw_state, 0.0),
        'grpo_invfreq_kl': (best_grpo_bal_state, 0.0),
        'verifiable_dpo': (best_dpo_state, 0.0),
    }
    test_preds = {name: _predict(st, test_x, prior, tau) for name, (st, tau) in arms.items()}
    test_results = {
        name: evaluate(test_y, pred, test_videos, test_lengths)
        for name, pred in test_preds.items()
    }
    comparisons = {
        'grpo_unweighted_vs_sft_standard': paired_video_delta(
            test_y, test_preds['sft_standard'], test_preds['grpo_unweighted'], test_videos,
        ),
        'grpo_invfreq_kl_vs_sft_standard': paired_video_delta(
            test_y, test_preds['sft_standard'], test_preds['grpo_invfreq_kl'], test_videos,
        ),
        'grpo_invfreq_kl_vs_grpo_unweighted': paired_video_delta(
            test_y, test_preds['grpo_unweighted'], test_preds['grpo_invfreq_kl'], test_videos,
        ),
        'verifiable_dpo_vs_sft_standard': paired_video_delta(
            test_y, test_preds['sft_standard'], test_preds['verifiable_dpo'], test_videos,
        ),
        'verifiable_dpo_vs_sft_balanced_tau': paired_video_delta(
            test_y, test_preds['sft_balanced_tau'], test_preds['verifiable_dpo'], test_videos,
        ),
        'grpo_invfreq_kl_vs_sft_balanced_tau': paired_video_delta(
            test_y, test_preds['sft_balanced_tau'], test_preds['grpo_invfreq_kl'], test_videos,
        ),
    }
    hacking_audit = detect_reward_hacking(
        grpo_unw_meta['trajectory'],
        grpo_unw_meta['trajectory'][0]['dev_class5_share'],
        grpo_unw_meta['trajectory'][0]['dev_macro_f1'],
    )
    payload = {
        'protocol': 'cluster_rig_holdout',
        'representation': 'trgb8__TemporalDiffPool',
        'splits': {'train': len(train_y), 'dev': len(dev_y), 'test': len(test_y),
                   'test_videos': len(np.unique(test_videos))},
        'train_prior': prior.tolist(),
        'config': asdict(config),
        'dev_selection': {
            'sft_standard': sft_std_info,
            'sft_balanced_tau': sft_bal_info,
            'grpo_unweighted': {k: v for k, v in grpo_unw_meta.items() if k != 'trajectory'},
            'grpo_invfreq_kl_candidates': bal_candidates,
            'grpo_invfreq_kl_selected': {k: v for k, v in best_grpo_bal_meta.items()
                                         if k != 'trajectory'},
            'verifiable_dpo_candidates': dpo_candidates,
            'verifiable_dpo_selected': {k: v for k, v in best_dpo_meta.items()
                                        if k != 'trajectory'},
        },
        'reward_hacking_audit': hacking_audit,
        'trajectories': {
            'grpo_unweighted': grpo_unw_meta['trajectory'],
            'grpo_invfreq_kl': best_grpo_bal_meta['trajectory'],
            'verifiable_dpo': best_dpo_meta['trajectory'],
        },
        'test_results': test_results,
        'paired_comparisons': comparisons,
        'elapsed_seconds': time.monotonic() - started,
    }
    out_path = OUT / 'rl_study_results.json'
    atomic_json(out_path, payload)
    atomic_json(OUT / 'rl_study_results.sha256.json', {'sha256': sha256(out_path)})
    for name, res in test_results.items():
        ci = res['macro_f1_ci95']
        c5 = res['prediction_proportions'][5]
        print(f'{name:20s} Macro-F1={res["macro_f1"]*100:5.2f}% '
              f'[{ci[0]*100:5.2f}, {ci[1]*100:5.2f}] '
              f'Acc={res["accuracy"]*100:5.2f}% class5={c5*100:5.2f}%', flush=True)
    return payload


if __name__ == '__main__':
    run_study()
