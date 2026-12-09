"""P3-b: ActionFormer-lite 1D multi-scale temporal action detector with boundary regression."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
import time
from typing import Any

import numpy as np

from ix.data.cpu_protocol import cpu_clips
def truth(clips: list[Any], videos: list[str]) -> list[dict[str, Any]]:
    return [{'video_id': c.video_id, 'label': c.label, 'start': c.start, 'stop': c.stop}
            for c in clips if c.video_id in videos and c.label < 5]
from ix.eval.temporal_metrics import detection_metrics, with_bootstrap
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256
from ix.vision.temporal_localization import soft_nms

TRAIN_FEAT_DIR = ROOT / 'outputs/v4_p3b/train_features'
P1B_OUT = ROOT / 'outputs/v4_p1b'
OUT = ROOT / 'outputs/v4_p3b'
STEP = 8

# Pyramid strides (in stride-8 cells) and regression ranges (in source frames)
LEVEL_STRIDES = (1, 2, 4, 8)
LEVEL_RANGES = ((0.0, 96.0), (48.0, 224.0), (144.0, 512.0), (320.0, 4096.0))


@dataclass(frozen=True)
class DetectorConfig:
    seeds: tuple[int, ...] = (42, 101, 202)
    hidden_dim: int = 192
    num_heads: int = 4
    dropout: float = 0.25
    epochs: int = 55
    lr: float = 0.0005
    weight_decay: float = 0.02
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    reg_weight: float = 2.0
    center_weight: float = 0.5
    center_radius: float = 2.0
    max_per_class: int = 60


def build_video_sequence(features: np.ndarray) -> np.ndarray:
    """Build rig-invariant (T, 5120) sequence: video-centered residual + bidirectional diff."""
    val = features.astype('float32')
    norms = np.maximum(np.linalg.norm(val, axis=1, keepdims=True), 1e-12)
    unit = val / norms
    bg = unit.mean(axis=0, keepdims=True)
    resid = unit - bg
    resid = resid / np.maximum(np.linalg.norm(resid, axis=1, keepdims=True), 1e-12)
    if len(unit) == 1:
        diff = np.zeros_like(unit)
    else:
        nxt = np.concatenate([unit[1:], unit[-1:]], axis=0)
        prv = np.concatenate([unit[:1], unit[:-1]], axis=0)
        diff = 0.5 * (nxt - prv)
    return np.concatenate([resid, diff], axis=1).astype('float32')


def encode_pyramid_targets(
    starts: np.ndarray,
    intervals: list[dict[str, Any]],
    num_classes: int = 5,
    center_radius: float = 2.0,
) -> list[dict[str, np.ndarray]]:
    """Assign FCOS/ActionFormer multi-scale classification, boundary distance, and centerness."""
    t_len = len(starts)
    level_targets = []
    cur_centers = starts.astype('float32') + STEP / 2.0

    for stride, (lo_dur, hi_dur) in zip(LEVEL_STRIDES, LEVEL_RANGES):
        n_loc = max(1, (t_len + stride - 1) // stride)
        # Compute cell centers at this pyramid level
        idx = np.minimum(np.arange(n_loc) * stride + stride // 2, t_len - 1)
        centers = cur_centers[idx]
        frame_stride = float(STEP * stride)
        cls_t = np.zeros((n_loc, num_classes), dtype='float32')
        reg_t = np.zeros((n_loc, 2), dtype='float32')
        cnt_t = np.zeros(n_loc, dtype='float32')
        pos_mask = np.zeros(n_loc, dtype=bool)
        best_dur = np.full(n_loc, np.inf, dtype='float32')

        for row in intervals:
            label = int(row['label'])
            if not 0 <= label < num_classes:
                continue
            gt_s = float(row['start'])
            gt_e = float(row['stop'])
            dur = max(1.0, gt_e - gt_s)
            if not (lo_dur <= dur <= hi_dur):
                continue
            mid = 0.5 * (gt_s + gt_e)
            rad = max(center_radius * frame_stride, 0.35 * dur)
            for pos in range(n_loc):
                c = float(centers[pos])
                if gt_s <= c <= gt_e and abs(c - mid) <= rad:
                    dl = max(0.0, c - gt_s) / frame_stride
                    dr = max(0.0, gt_e - c) / frame_stride
                    cls_t[pos, label] = 1.0
                    if dur < best_dur[pos]:
                        best_dur[pos] = dur
                        reg_t[pos, 0] = dl
                        reg_t[pos, 1] = dr
                        hi_d = max(dl, dr, 1e-6)
                        lo_d = min(dl, dr)
                        cnt_t[pos] = float(np.sqrt(lo_d / hi_d))
                        pos_mask[pos] = True
        level_targets.append({
            'centers': centers,
            'frame_stride': np.array(frame_stride, dtype='float32'),
            'cls': cls_t,
            'reg': reg_t,
            'centerness': cnt_t,
            'pos_mask': pos_mask,
        })
    return level_targets


def decode_pyramid_proposals(
    video_id: str,
    bounds: tuple[int, int],
    starts: np.ndarray,
    level_outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    score_threshold: float,
    centerness_power: float,
    nms_sigma: float,
    observable_cells: np.ndarray | None = None,
    max_per_class: int = 60,
) -> list[dict[str, Any]]:
    """Decode multi-scale (cls_prob, reg_dist, centerness) predictions into Soft-NMS proposals."""
    t_len = len(starts)
    base_centers = starts.astype('float32') + STEP / 2.0
    per_class: dict[int, list[dict[str, Any]]] = {c: [] for c in range(5)}

    for stride, (cls_prob, reg_dist, cent_prob) in zip(LEVEL_STRIDES, level_outputs):
        n_loc = len(cls_prob)
        frame_stride = float(STEP * stride)
        idx = np.minimum(np.arange(n_loc) * stride + stride // 2, t_len - 1)
        centers = base_centers[idx]
        scores = cls_prob * (np.clip(cent_prob[:, None], 1e-4, 1.0) ** centerness_power)
        if observable_cells is not None and len(observable_cells) > 0:
            obs_idx = np.minimum(idx, len(observable_cells) - 1)
            scores[~observable_cells[obs_idx]] = 0.0

        for pos in range(n_loc):
            c = float(centers[pos])
            start_f = max(bounds[0], int(round(c - float(reg_dist[pos, 0]) * frame_stride)))
            stop_f = min(bounds[1], int(round(c + float(reg_dist[pos, 1]) * frame_stride)))
            if stop_f <= start_f + 4:
                continue
            for label in range(5):
                sc = float(scores[pos, label])
                if sc >= score_threshold:
                    per_class[label].append({
                        'video_id': video_id,
                        'label': label,
                        'start': start_f,
                        'stop': stop_f,
                        'score': sc,
                    })

    selected: list[dict[str, Any]] = []
    for label in range(5):
        cands = sorted(per_class[label], key=lambda r: -r['score'])[:max_per_class * 4]
        selected.extend(soft_nms(cands, nms_sigma)[:max_per_class])
    return selected


def _build_detector(in_dim: int, config: DetectorConfig) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ResBlock1D(nn.Module):
        def __init__(self, dim: int, dilation: int, dropout: float) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.GroupNorm(8, dim),
                nn.GELU(),
                nn.Conv1d(dim, dim, 3, padding=dilation, dilation=dilation),
                nn.GroupNorm(8, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(dim, dim, 3, padding=1),
            )

        def forward(self, x: Any) -> Any:
            return x + self.net(x)

    class ActionFormerLite(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            dim = config.hidden_dim
            self.input_proj = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.stem = nn.Sequential(
                ResBlock1D(dim, 1, config.dropout),
                ResBlock1D(dim, 2, config.dropout),
            )
            enc_layer = nn.TransformerEncoderLayer(
                dim, config.num_heads, dim * 2, dropout=config.dropout,
                activation='gelu', batch_first=True, norm_first=True,
            )
            self.global_ctx = nn.TransformerEncoder(enc_layer, 2, enable_nested_tensor=False)
            self.down_layers = nn.ModuleList([
                nn.Sequential(
                    nn.Conv1d(dim, dim, 3, stride=2, padding=1),
                    ResBlock1D(dim, 1, config.dropout),
                ) for _ in range(len(LEVEL_STRIDES) - 1)
            ])
            self.cls_head = nn.Sequential(
                nn.Conv1d(dim, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.GELU(),
                nn.Conv1d(dim, 5, 1),
            )
            self.reg_head = nn.Sequential(
                nn.Conv1d(dim, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.GELU(),
                nn.Conv1d(dim, 2, 1),
            )
            self.cnt_head = nn.Sequential(
                nn.Conv1d(dim, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.GELU(),
                nn.Conv1d(dim, 1, 1),
            )
            # Focal loss prior bias initialization (-2.19 => p ~ 0.1)
            nn.init.constant_(self.cls_head[-1].bias, -2.19)

        def forward(self, seq: Any) -> list[tuple[Any, Any, Any]]:
            # seq: (1, T, in_dim)
            h = self.input_proj(seq)
            h = self.stem(h.transpose(1, 2)).transpose(1, 2)
            # Sinusoidal positional signal for long-range context
            t_len = h.shape[1]
            pos = torch.linspace(-1.0, 1.0, t_len, device=h.device).view(1, t_len, 1)
            h = self.global_ctx(h + pos * 0.05)
            feat = h.transpose(1, 2)  # (1, dim, T)
            levels = [feat]
            for down in self.down_layers:
                if levels[-1].shape[-1] == 1:
                    levels.append(levels[-1])
                else:
                    levels.append(down(levels[-1]))
            outputs = []
            for lvl in levels:
                cls_l = self.cls_head(lvl).squeeze(0).transpose(0, 1)
                reg_l = F.softplus(self.reg_head(lvl).squeeze(0).transpose(0, 1))
                cnt_l = self.cnt_head(lvl).squeeze(0).squeeze(0)
                outputs.append((cls_l, reg_l, cnt_l))
            return outputs

    return ActionFormerLite()


def _load_video_dataset(role: str, all_clips: list[Any]) -> list[dict[str, Any]]:
    split = read_json(ROOT / 'outputs/v4_p02/rig_cluster_split.json')
    videos = split['partitions'][role]['videos']
    targets_by_vid: dict[str, list[dict[str, Any]]] = {v: [] for v in videos}
    for row in truth(all_clips, videos):
        targets_by_vid[row['video_id']].append(row)

    rows = []
    for vid in videos:
        if role == 'cluster_train':
            meta = read_json(TRAIN_FEAT_DIR / f'{vid}.json')
            feat_path = Path(meta['feature_path'])
            obs = None
        else:
            meta = read_json(P1B_OUT / 'scored' / f'{vid}.json')
            feat_path = Path(meta['feature_path'])
            obs = np.asarray(meta['observable'], dtype=bool)
        assert sha256(feat_path) == meta['feature_sha256']
        feats = np.load(feat_path, allow_pickle=False)
        seq = build_video_sequence(feats)
        starts = np.asarray(meta['starts'], dtype='int64')
        rows.append({
            'video_id': vid,
            'seq': seq,
            'starts': starts,
            'bounds': tuple(meta['bounds']),
            'observable': obs,
            'intervals': targets_by_vid[vid],
        })
    return rows


def _focal_loss(logits: Any, targets: Any, alpha: float, gamma: float) -> Any:
    import torch
    from torch.nn import functional as F

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    prob = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, prob, 1.0 - prob)
    w = torch.where(targets > 0.5, alpha, 1.0 - alpha)
    return (w * ((1.0 - pt).clamp_min(1e-6) ** gamma) * bce).sum()


def _diou_1d_loss(pred: Any, target: Any) -> Any:
    import torch

    pl, pr = pred[:, 0], pred[:, 1]
    tl, tr = target[:, 0], target[:, 1]
    inter = torch.minimum(pl, tl) + torch.minimum(pr, tr)
    union = (pl + pr) + (tl + tr) - inter + 1e-6
    iou = inter / union
    enclose = torch.maximum(pl, tl) + torch.maximum(pr, tr) + 1e-6
    p_center = 0.5 * (pr - pl)
    t_center = 0.5 * (tr - tl)
    diou = iou - ((p_center - t_center) ** 2) / (enclose ** 2)
    return (1.0 - diou).sum()


def _train_one_seed(train_data: list[dict[str, Any]], dev_data: list[dict[str, Any]],
                    dev_targets: list[dict[str, Any]], config: DetectorConfig,
                    seed: int) -> tuple[dict[str, Any], float]:
    import torch
    from torch.nn import functional as F

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    in_dim = train_data[0]['seq'].shape[1]
    model = _build_detector(in_dim, config).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=config.epochs)

    # Pre-build GPU tensors and targets for all 110 train videos
    gpu_train = []
    for item in train_data:
        t_seq = torch.from_numpy(item['seq']).unsqueeze(0).cuda()
        lvl_t = encode_pyramid_targets(
            item['starts'], item['intervals'], 5, config.center_radius,
        )
        t_lvls = [
            (
                torch.from_numpy(t['cls']).cuda(),
                torch.from_numpy(t['reg']).cuda(),
                torch.from_numpy(t['centerness']).cuda(),
                torch.from_numpy(t['pos_mask']).cuda(),
            )
            for t in lvl_t
        ]
        gpu_train.append((t_seq, t_lvls))

    best_score = -1.0
    best_state: dict[str, Any] = {}

    for epoch in range(1, config.epochs + 1):
        model.train()
        order = rng.permutation(len(gpu_train))
        opt.zero_grad(set_to_none=True)
        accum = 0
        for step_idx, idx in enumerate(order):
            seq, targets = gpu_train[int(idx)]
            aug = F.dropout(seq, p=0.15, training=True)
            aug = aug + torch.randn_like(aug) * 0.02
            preds = model(aug)
            cls_loss = torch.tensor(0.0, device='cuda')
            reg_loss = torch.tensor(0.0, device='cuda')
            cnt_loss = torch.tensor(0.0, device='cuda')
            pos_count = 0
            for (c_out, r_out, k_out), (c_t, r_t, k_t, mask) in zip(preds, targets):
                n = min(len(c_out), len(c_t))
                cls_loss = cls_loss + _focal_loss(
                    c_out[:n], c_t[:n], config.focal_alpha, config.focal_gamma,
                )
                m = mask[:n]
                if m.any():
                    pos_count += int(m.sum().item())
                    reg_loss = reg_loss + _diou_1d_loss(r_out[:n][m], r_t[:n][m])
                    cnt_loss = cnt_loss + F.binary_cross_entropy_with_logits(
                        k_out[:n][m], k_t[:n][m], reduction='sum',
                    )
            denom = max(1.0, float(pos_count))
            loss = (cls_loss + config.reg_weight * reg_loss +
                    config.center_weight * cnt_loss) / denom
            (loss / 4.0).backward()
            accum += 1
            if accum == 4 or step_idx == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
        sched.step()

        if epoch >= 15 and (epoch % 5 == 0 or epoch == config.epochs):
            dev_raw = _infer_videos(model, dev_data)
            preds_dev = [
                row
                for item, outs in zip(dev_data, dev_raw)
                for row in decode_pyramid_proposals(
                    item['video_id'], item['bounds'], item['starts'], outs,
                    score_threshold=0.15, centerness_power=0.5, nms_sigma=0.5,
                    observable_cells=item['observable'], max_per_class=config.max_per_class,
                )
            ]
            m = detection_metrics(dev_targets, preds_dev)
            obj = 0.5 * m['0.5']['mAP'] + 0.35 * m['0.3']['mAP'] + 0.15 * m['0.7']['mAP']
            if obj > best_score:
                best_score = obj
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f'  [seed={seed} ep={epoch:2d}] dev mAP@.3={m["0.3"]["mAP"]*100:5.2f}% '
                      f'mAP@.5={m["0.5"]["mAP"]*100:5.2f}% mAP@.7={m["0.7"]["mAP"]*100:5.2f}% '
                      f'AR={m["macro_ar"]*100:5.2f}%', flush=True)

    del model, opt, gpu_train
    torch.cuda.empty_cache()
    return best_state, best_score


def _infer_videos(model: Any, dataset: list[dict[str, Any]]
                  ) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    import torch

    model.eval()
    results = []
    with torch.inference_mode():
        for item in dataset:
            seq = torch.from_numpy(item['seq']).unsqueeze(0).cuda()
            outs = model(seq)
            lvl_np = [
                (
                    torch.sigmoid(c).cpu().numpy(),
                    r.cpu().numpy(),
                    torch.sigmoid(k).cpu().numpy(),
                )
                for c, r, k in outs
            ]
            results.append(lvl_np)
    return results


def _ensemble_infer(states: list[dict[str, Any]], dataset: list[dict[str, Any]],
                    config: DetectorConfig
                    ) -> list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    import torch

    in_dim = dataset[0]['seq'].shape[1]
    all_runs = []
    for st in states:
        model = _build_detector(in_dim, config).cuda().eval()
        model.load_state_dict(st)
        all_runs.append(_infer_videos(model, dataset))
        del model
    torch.cuda.empty_cache()

    averaged = []
    for v_idx in range(len(dataset)):
        v_lvls = []
        for l_idx in range(len(LEVEL_STRIDES)):
            cls_avg = np.mean([run[v_idx][l_idx][0] for run in all_runs], axis=0)
            reg_avg = np.mean([run[v_idx][l_idx][1] for run in all_runs], axis=0)
            cnt_avg = np.mean([run[v_idx][l_idx][2] for run in all_runs], axis=0)
            v_lvls.append((cls_avg, reg_avg, cnt_avg))
        averaged.append(v_lvls)
    return averaged


def run_p3b(config: DetectorConfig = DetectorConfig()) -> dict[str, Any]:
    started = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    all_clips = cpu_clips()
    train_data = _load_video_dataset('cluster_train', all_clips)
    dev_data = _load_video_dataset('cluster_dev', all_clips)
    test_data = _load_video_dataset('cluster_test', all_clips)
    dev_targets = [r for item in dev_data for r in item['intervals']]
    test_targets = [r for item in test_data for r in item['intervals']]
    test_videos = [item['video_id'] for item in test_data]

    print(f'Loaded full-video sequences: train={len(train_data)} dev={len(dev_data)} '
          f'test={len(test_data)} (test intervals={len(test_targets)})', flush=True)

    states = []
    seed_scores = []
    for seed in config.seeds:
        st, sc = _train_one_seed(train_data, dev_data, dev_targets, config, seed)
        states.append(st)
        seed_scores.append({'seed': seed, 'best_dev_obj': sc})

    # Lock decoding hyperparameters strictly on cluster_dev (38 videos)
    dev_outs = _ensemble_infer(states, dev_data, config)
    best_obj = -1.0
    best_dec = {'score_threshold': 0.15, 'centerness_power': 0.5, 'nms_sigma': 0.5}
    for th, cp, sig in product((0.10, 0.15, 0.22), (0.0, 0.5, 1.0), (0.4, 0.6)):
        preds = [
            row
            for item, outs in zip(dev_data, dev_outs)
            for row in decode_pyramid_proposals(
                item['video_id'], item['bounds'], item['starts'], outs,
                score_threshold=th, centerness_power=cp, nms_sigma=sig,
                observable_cells=item['observable'], max_per_class=config.max_per_class,
            )
        ]
        m = detection_metrics(dev_targets, preds)
        obj = 0.5 * m['0.5']['mAP'] + 0.35 * m['0.3']['mAP'] + 0.15 * m['0.7']['mAP']
        if obj > best_obj:
            best_obj = obj
            best_dec = {'score_threshold': th, 'centerness_power': cp, 'nms_sigma': sig,
                        'dev_mAP30': m['0.3']['mAP'], 'dev_mAP50': m['0.5']['mAP'],
                        'dev_mAP70': m['0.7']['mAP'], 'dev_macro_ar': m['macro_ar']}
    lock_path = OUT / 'dev_locked.json'
    atomic_json(lock_path, {'seed_scores': seed_scores, 'winner_decode': best_dec})
    print(f'Dev-locked ensemble: mAP@.3={best_dec["dev_mAP30"]*100:.2f}% '
          f'mAP@.5={best_dec["dev_mAP50"]*100:.2f}% '
          f'mAP@.7={best_dec["dev_mAP70"]*100:.2f}% '
          f'AR={best_dec["dev_macro_ar"]*100:.2f}%', flush=True)

    # Single locked evaluation on frozen cluster_test (44 unseen videos / 449 intervals)
    test_outs = _ensemble_infer(states, test_data, config)
    test_preds = [
        row
        for item, outs in zip(test_data, test_outs)
        for row in decode_pyramid_proposals(
            item['video_id'], item['bounds'], item['starts'], outs,
            score_threshold=best_dec['score_threshold'],
            centerness_power=best_dec['centerness_power'],
            nms_sigma=best_dec['nms_sigma'],
            observable_cells=item['observable'], max_per_class=config.max_per_class,
        )
    ]
    test_metrics = with_bootstrap(test_targets, test_preds, test_videos)
    p1b_base = read_json(P1B_OUT / 'test_evaluated_once.json')['metrics']

    comparison = {}
    for method in ('flow', 'raw', 'smooth'):
        b = p1b_base[method]
        comparison[method] = {
            'mAP@0.3': b['0.3']['mAP'], 'mAP@0.5': b['0.5']['mAP'],
            'mAP@0.7': b['0.7']['mAP'], 'macro_ar': b['macro_ar'],
            'proposal_mAP@0.3': b['proposal_class_agnostic']['0.3']['mAP'],
            'proposal_mAP@0.5': b['proposal_class_agnostic']['0.5']['mAP'],
            'predictions': b['predictions'],
        }
    comparison['actionformer_lite_p3b'] = {
        'mAP@0.3': test_metrics['0.3']['mAP'],
        'mAP@0.5': test_metrics['0.5']['mAP'],
        'mAP@0.7': test_metrics['0.7']['mAP'],
        'macro_ar': test_metrics['macro_ar'],
        'proposal_mAP@0.3': test_metrics['proposal_class_agnostic']['0.3']['mAP'],
        'proposal_mAP@0.5': test_metrics['proposal_class_agnostic']['0.5']['mAP'],
        'predictions': test_metrics['predictions'],
    }
    payload = {
        'config': asdict(config),
        'lock_sha256': sha256(lock_path),
        'dev_locked': best_dec,
        'test_metrics': test_metrics,
        'comparison_vs_p1b': comparison,
        'elapsed_seconds': time.monotonic() - started,
    }
    atomic_json(OUT / 'actionformer_lite.predictions.json', test_preds)
    res_path = OUT / 'detector_results.json'
    atomic_json(res_path, payload)
    atomic_json(OUT / 'detector_results.sha256.json', {'sha256': sha256(res_path)})
    for name, row in comparison.items():
        print(f'{name:24s} mAP@.3={row["mAP@0.3"]*100:5.2f}% '
              f'mAP@.5={row["mAP@0.5"]*100:5.2f}% '
              f'mAP@.7={row["mAP@0.7"]*100:5.2f}% '
              f'AR={row["macro_ar"]*100:5.2f}% '
              f'Prop@.3={row["proposal_mAP@0.3"]*100:5.2f}% '
              f'Prop@.5={row["proposal_mAP@0.5"]*100:5.2f}%', flush=True)
    return payload


if __name__ == '__main__':
    run_p3b()
