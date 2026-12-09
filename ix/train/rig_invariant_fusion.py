"""P3-a: Dual-stream (TRGB8 + Gray16 + Physical Flow), video background centering, and Rig-DANN."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np

from ix.data.cathaction import Clip
from ix.eval.action_metrics import evaluate, from_confusion
from ix.features.motion import clip_key
from ix.features.vlm_vision import KINDS, load_feature
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256
from ix.train.action_probe import adjust_logits, fit_scaler, quick_f1
from ix.train.action_rl_study import paired_video_delta
from ix.train.temporal_heads import split_clips

OUT = ROOT / 'outputs/v4_p3a'
MOTION_ROOT = ROOT / 'outputs/v4_p01a/motion_features'


@dataclass(frozen=True)
class FusionConfig:
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404)
    epochs: int = 90
    patience: int = 18
    batch_size: int = 128
    lr: float = 0.0008
    weight_decay: float = 0.03
    bottleneck: int = 192
    dropout: float = 0.35
    feature_dropout: float = 0.15
    noise_std: float = 0.03
    mixup_alpha: float = 0.4
    label_smoothing: float = 0.05
    dann_lambda: float = 0.15
    taus: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def pool_sequence_rich(seq: np.ndarray, video_mean: np.ndarray | None = None) -> np.ndarray:
    """Pool (T, D) frame sequence into 6D temporal stats with optional video background removal."""
    value = seq.astype('float32')
    value = value / np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)
    if video_mean is not None:
        centered = value - video_mean[None, :]
        centered = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
        value = centered
    mid = max(1, len(value) // 2)
    half_shift = value[mid:].mean(0) - value[:mid].mean(0)
    changes = np.diff(value, axis=0)
    return np.concatenate([
        value.mean(0),
        value.std(0),
        value[-1] - value[0],
        half_shift,
        np.abs(changes).mean(0),
        changes.mean(0),
    ])


def compute_video_means(clips: list[Clip], raw_seqs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Compute unsupervised per-video mean L2-normalized embedding (zero labels accessed)."""
    buckets: dict[str, list[np.ndarray]] = {}
    for clip, seq in zip(clips, raw_seqs):
        val = seq.astype('float32')
        val = val / np.maximum(np.linalg.norm(val, axis=1, keepdims=True), 1e-12)
        buckets.setdefault(clip.video_id, []).append(val.mean(0))
    return {vid: np.mean(rows, axis=0).astype('float32') for vid, rows in buckets.items()}


def load_motion_vector(clip: Clip) -> np.ndarray:
    """Load cached duration-free optical-flow descriptor (fallback zeros if unavailable)."""
    path = MOTION_ROOT / clip.video_id / f'{clip_key(clip)}.npy'
    if not path.is_file():
        return np.zeros(14, dtype='float32')
    arr = np.load(path, allow_pickle=False).astype('float32')
    if arr.ndim == 2:
        return np.concatenate([arr.mean(0), arr.std(0), arr.max(0)])
    return arr.ravel()


def _extract_streams(clips: list[Clip], center_video: bool
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trgb_raw = [load_feature(c, KINDS[1]).astype('float32') for c in clips]
    gray_raw = [load_feature(c, KINDS[0]).astype('float32') for c in clips]
    trgb_means = compute_video_means(clips, trgb_raw) if center_video else {}
    gray_means = compute_video_means(clips, gray_raw) if center_video else {}
    trgb = np.stack([
        pool_sequence_rich(seq, trgb_means.get(c.video_id)) for c, seq in zip(clips, trgb_raw)
    ])
    gray = np.stack([
        pool_sequence_rich(seq, gray_means.get(c.video_id)) for c, seq in zip(clips, gray_raw)
    ])
    flow = np.stack([load_motion_vector(c) for c in clips]).astype('float32')
    return trgb, gray, flow


def _scale_stream(train: np.ndarray, dev: np.ndarray, test: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, scale = fit_scaler(train)
    return (
        ((train - mean) / scale).astype('float32'),
        ((dev - mean) / scale).astype('float32'),
        ((test - mean) / scale).astype('float32'),
    )


def _build_fusion_model(dims: list[int], bottleneck: int, dropout: float,
                        num_domains: int = 0) -> Any:
    import torch
    from torch import nn

    class GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, lambd: float) -> Any:
            ctx.lambd = lambd
            return x.view_as(x)

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, None]:
            return -ctx.lambd * grad_output, None

    class GatedMultiStreamNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.branches = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, bottleneck),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ) for dim in dims
            ])
            fused_dim = bottleneck * len(dims)
            self.gate = nn.Sequential(nn.Linear(fused_dim, len(dims)), nn.Softmax(dim=-1))
            self.fusion = nn.Sequential(
                nn.LayerNorm(fused_dim),
                nn.Linear(fused_dim, bottleneck),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.classifier = nn.Linear(bottleneck, 6)
            self.domain_head = (
                nn.Sequential(nn.Linear(bottleneck, 64), nn.GELU(), nn.Linear(64, num_domains))
                if num_domains > 1 else None
            )

        def forward(self, xs: list[Any], lambd: float = 0.0) -> tuple[Any, Any]:
            encoded = [branch(x) for branch, x in zip(self.branches, xs)]
            concat = torch.cat(encoded, dim=-1)
            weights = self.gate(concat)
            gated = torch.cat([encoded[i] * weights[:, i:i + 1] for i in range(len(encoded))], -1)
            latent = self.fusion(gated + 0.5 * concat)
            logits = self.classifier(latent)
            dom_logits = None
            if self.domain_head is not None and lambd > 0.0:
                dom_logits = self.domain_head(GradReverse.apply(latent, lambd))
            return logits, dom_logits

    return GatedMultiStreamNet()


def _train_arm(
    train_streams: list[np.ndarray],
    train_y: np.ndarray,
    dev_streams: list[np.ndarray],
    dev_y: np.ndarray,
    test_streams: list[np.ndarray],
    config: FusionConfig,
    seed: int,
    balanced: bool = False,
    domain_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    n_domains = int(domain_ids.max() + 1) if domain_ids is not None else 0
    model = _build_fusion_model(
        [s.shape[1] for s in train_streams], config.bottleneck, config.dropout, n_domains,
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.epochs)

    txs = [torch.from_numpy(s).cuda() for s in train_streams]
    dxs = [torch.from_numpy(s).cuda() for s in dev_streams]
    ex_s = [torch.from_numpy(s).cuda() for s in test_streams]
    ty = torch.from_numpy(train_y).cuda()
    td = torch.from_numpy(domain_ids).cuda() if domain_ids is not None else None

    prior = np.bincount(train_y, minlength=6).astype('float32')
    prior /= prior.sum()
    cls_w = torch.from_numpy(1.0 / (6.0 * prior)).cuda() if balanced else None

    best_f1 = -1.0
    best_tau = 0.0
    best_dev_logits: np.ndarray | None = None
    best_state: dict[str, Any] = {}
    last_imp = 0

    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(train_y), device='cuda')
        progress = epoch / max(1, config.epochs - 1)
        lambd = config.dann_lambda * (2.0 / (1.0 + np.exp(-5.0 * progress)) - 1.0)
        for idx in order.split(config.batch_size):
            bxs = []
            for tx in txs:
                aug = F.dropout(tx[idx], p=config.feature_dropout, training=True)
                aug = aug + torch.randn_like(aug) * config.noise_std
                bxs.append(aug)
            by = ty[idx]
            if config.mixup_alpha > 0 and len(idx) > 4:
                lam = float(rng.beta(config.mixup_alpha, config.mixup_alpha))
                perm = torch.randperm(len(idx), device='cuda')
                mxs = [lam * x + (1.0 - lam) * x[perm] for x in bxs]
                logits, dom_logits = model(mxs, lambd=lambd if td is not None else 0.0)
                loss = lam * F.cross_entropy(
                    logits, by, weight=cls_w, label_smoothing=config.label_smoothing,
                ) + (1.0 - lam) * F.cross_entropy(
                    logits, by[perm], weight=cls_w, label_smoothing=config.label_smoothing,
                )
            else:
                logits, dom_logits = model(bxs, lambd=lambd if td is not None else 0.0)
                loss = F.cross_entropy(
                    logits, by, weight=cls_w, label_smoothing=config.label_smoothing,
                )
            if dom_logits is not None and td is not None:
                loss = loss + 0.3 * F.cross_entropy(dom_logits, td[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            d_logits = model(dxs, lambd=0.0)[0].cpu().numpy()
        improved = False
        for tau in config.taus:
            val = quick_f1(dev_y, adjust_logits(d_logits, prior, tau).argmax(1))
            if val > best_f1:
                best_f1 = val
                best_tau = tau
                best_dev_logits = d_logits
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                improved = True
        if improved:
            last_imp = epoch
        if epoch - last_imp >= config.patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        test_logits = model(ex_s, lambd=0.0)[0].cpu().numpy()
    del model, opt, txs, dxs, ex_s, ty, td
    torch.cuda.empty_cache()
    return {
        'dev_macro_f1': best_f1,
        'tau': best_tau,
        'dev_logits': best_dev_logits,
        'test_logits': test_logits,
        'prior': prior,
    }


def run_protocol(protocol: str, config: FusionConfig = FusionConfig()) -> dict[str, Any]:
    data = split_clips(protocol)
    train_clips, dev_clips, test_clips = data['train'], data['dev'], data['test']
    train_y = np.array([c.label for c in train_clips])
    dev_y = np.array([c.label for c in dev_clips])
    test_y = np.array([c.label for c in test_clips])
    test_vids = np.array([c.video_id for c in test_clips])
    test_lens = np.array([c.length for c in test_clips])
    prior = np.bincount(train_y, minlength=6).astype('float32')
    prior /= prior.sum()

    # Load domain cluster IDs strictly for cluster_train (for Rig-DANN)
    domain_ids = None
    if protocol == 'cluster':
        split_meta = read_json(ROOT / 'outputs/v4_p02/rig_cluster_split.json')
        vmap = split_meta['video_cluster']
        unique_rigs = sorted({vmap[c.video_id] for c in train_clips})
        rig_to_id = {r: i for i, r in enumerate(unique_rigs)}
        domain_ids = np.array([rig_to_id[vmap[c.video_id]] for c in train_clips], dtype='int64')

    # Extract raw & video-centered streams
    tr_raw_t, tr_raw_g, tr_flow = _extract_streams(train_clips, center_video=False)
    dv_raw_t, dv_raw_g, dv_flow = _extract_streams(dev_clips, center_video=False)
    te_raw_t, te_raw_g, te_flow = _extract_streams(test_clips, center_video=False)

    tr_cen_t, tr_cen_g, _ = _extract_streams(train_clips, center_video=True)
    dv_cen_t, dv_cen_g, _ = _extract_streams(dev_clips, center_video=True)
    te_cen_t, te_cen_g, _ = _extract_streams(test_clips, center_video=True)

    s_raw_t = _scale_stream(tr_raw_t, dv_raw_t, te_raw_t)
    s_raw_g = _scale_stream(tr_raw_g, dv_raw_g, te_raw_g)
    s_cen_t = _scale_stream(tr_cen_t, dv_cen_t, te_cen_t)
    s_cen_g = _scale_stream(tr_cen_g, dv_cen_g, te_cen_g)
    s_flow = _scale_stream(tr_flow, dv_flow, te_flow)

    arm_specs: list[tuple[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]], bool]] = [
        ('arm0_trgb8_rich', [s_raw_t], False),
        ('arm1_dual_raw', [s_raw_t, s_raw_g], False),
        ('arm2_trgb8_vid_centered', [s_cen_t], False),
        ('arm3_dual_vid_centered_flow', [s_cen_t, s_cen_g, s_flow], False),
        ('arm4_dual_raw_plus_centered_flow', [s_raw_t, s_cen_t, s_cen_g, s_flow], False),
    ]
    if domain_ids is not None:
        arm_specs.append(('arm5_dual_centered_flow_dann', [s_cen_t, s_cen_g, s_flow], True))

    obs_ids: set[str] = set()
    if protocol == 'official':
        obs_meta = read_json(ROOT / 'outputs/v4_p02/observability_audit.json')
        obs_ids = set(obs_meta['external_observable_sample_ids'])
    obs_mask = np.array([c.sample_id in obs_ids for c in test_clips], dtype=bool)

    arm_outputs: dict[str, Any] = {}
    arm_preds: dict[str, np.ndarray] = {}
    best_arm_name = ''
    best_arm_dev = -1.0

    for name, streams, use_dann in arm_specs:
        tr_s = [x[0] for x in streams]
        dv_s = [x[1] for x in streams]
        te_s = [x[2] for x in streams]
        dom = domain_ids if use_dann else None
        # Compare standard & balanced loss on dev (seed 42)
        cand_std = _train_arm(tr_s, train_y, dv_s, dev_y, te_s, config, 42, False, dom)
        cand_bal = _train_arm(tr_s, train_y, dv_s, dev_y, te_s, config, 42, True, dom)
        chosen = cand_bal if cand_bal['dev_macro_f1'] > cand_std['dev_macro_f1'] else cand_std
        loss_mode = 'balanced' if chosen is cand_bal else 'standard'
        pred = adjust_logits(chosen['test_logits'], prior, chosen['tau']).argmax(1)
        arm_preds[name] = pred
        res = evaluate(test_y, pred, test_vids, test_lens)
        entry: dict[str, Any] = {
            'loss_mode': loss_mode,
            'dev_macro_f1': chosen['dev_macro_f1'],
            'tau': chosen['tau'],
            'test': res,
        }
        if protocol == 'official' and obs_mask.any():
            entry['test_observable_504'] = evaluate(
                test_y[obs_mask], pred[obs_mask], test_vids[obs_mask], test_lens[obs_mask],
            )
        arm_outputs[name] = entry
        if chosen['dev_macro_f1'] > best_arm_dev:
            best_arm_dev = chosen['dev_macro_f1']
            best_arm_name = name
        ci = res['macro_f1_ci95']
        obs_txt = ''
        if 'test_observable_504' in entry:
            obs_txt = f" obs504={entry['test_observable_504']['macro_f1']*100:5.2f}%"
        print(f'[{protocol}] {name:34s} dev={chosen["dev_macro_f1"]*100:5.2f}% '
              f'test={res["macro_f1"]*100:5.2f}% [{ci[0]*100:5.2f},{ci[1]*100:5.2f}] '
              f'acc={res["accuracy"]*100:5.2f}%{obs_txt}', flush=True)

    # 5-seed ensemble of the dev-selected winning architecture (zero test peeking!)
    win_spec = [sp for sp in arm_specs if sp[0] == best_arm_name][0]
    win_bal = arm_outputs[best_arm_name]['loss_mode'] == 'balanced'
    tr_s = [x[0] for x in win_spec[1]]
    dv_s = [x[1] for x in win_spec[1]]
    te_s = [x[2] for x in win_spec[1]]
    dom = domain_ids if win_spec[2] else None
    dev_logits_list = []
    test_logits_list = []
    for seed in config.seeds:
        run_s = _train_arm(tr_s, train_y, dv_s, dev_y, te_s, config, seed, win_bal, dom)
        dev_logits_list.append(run_s['dev_logits'])
        test_logits_list.append(run_s['test_logits'])
    ens_dev = np.mean(dev_logits_list, axis=0)
    ens_test = np.mean(test_logits_list, axis=0)
    ens_tau = max(
        config.taus,
        key=lambda t: quick_f1(dev_y, adjust_logits(ens_dev, prior, t).argmax(1)),
    )
    ens_dev_f1 = quick_f1(dev_y, adjust_logits(ens_dev, prior, ens_tau).argmax(1))
    ens_pred = adjust_logits(ens_test, prior, ens_tau).argmax(1)
    ens_res = evaluate(test_y, ens_pred, test_vids, test_lens)
    ens_entry: dict[str, Any] = {
        'base_arm': best_arm_name,
        'seeds': list(config.seeds),
        'dev_macro_f1': ens_dev_f1,
        'tau': ens_tau,
        'test': ens_res,
    }
    if protocol == 'official' and obs_mask.any():
        ens_entry['test_observable_504'] = evaluate(
            test_y[obs_mask], ens_pred[obs_mask], test_vids[obs_mask], test_lens[obs_mask],
        )
    arm_outputs['arm6_dev_winner_5seed_ensemble'] = ens_entry
    arm_preds['arm6_dev_winner_5seed_ensemble'] = ens_pred
    ci = ens_res['macro_f1_ci95']
    obs_txt = ''
    if 'test_observable_504' in ens_entry:
        obs_txt = f" obs504={ens_entry['test_observable_504']['macro_f1']*100:5.2f}%"
    print(f'[{protocol}] {"arm6_dev_winner_5seed_ensemble":34s} dev={ens_dev_f1*100:5.2f}% '
          f'test={ens_res["macro_f1"]*100:5.2f}% [{ci[0]*100:5.2f},{ci[1]*100:5.2f}] '
          f'acc={ens_res["accuracy"]*100:5.2f}%{obs_txt}', flush=True)

    # Paired statistical comparison vs arm0 and vs locked P0-2 H1-MLP-Diff predictions
    comparisons = {
        'ensemble_vs_arm0': paired_video_delta(
            test_y, arm_preds['arm0_trgb8_rich'], ens_pred, test_vids,
        ),
        'best_single_vs_arm0': paired_video_delta(
            test_y, arm_preds['arm0_trgb8_rich'], arm_preds[best_arm_name], test_vids,
        ),
    }
    p02_path = ROOT / 'outputs/v4_p02/temporal_results.json'
    if p02_path.is_file():
        p02 = read_json(p02_path)
        key = f'{protocol}__trgb8__H1-MLP-Diff'
        if key in p02 and 'test_predictions' in p02[key]:
            p02_pred = np.asarray(p02[key]['test_predictions'], dtype='int64')
            if len(p02_pred) == len(test_y):
                comparisons['ensemble_vs_p02_champion'] = paired_video_delta(
                    test_y, p02_pred, ens_pred, test_vids,
                )
                comparisons['best_single_vs_p02_champion'] = paired_video_delta(
                    test_y, p02_pred, arm_preds[best_arm_name], test_vids,
                )
    return {
        'protocol': protocol,
        'dev_selected_arm': best_arm_name,
        'arms': arm_outputs,
        'paired_comparisons': comparisons,
    }


def main() -> None:
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = FusionConfig()
    results = {
        'config': asdict(cfg),
        'cluster': run_protocol('cluster', cfg),
        'official': run_protocol('official', cfg),
        'elapsed_seconds': time.monotonic() - started,
    }
    out_path = OUT / 'fusion_results.json'
    atomic_json(out_path, results)
    atomic_json(OUT / 'fusion_results.sha256.json', {'sha256': sha256(out_path)})
    print(f'Completed P3-a in {results["elapsed_seconds"]:.1f}s -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
