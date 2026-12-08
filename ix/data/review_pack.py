"""Training-only anonymous label evidence for human semantic review."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ix.data.cathaction import Clip, frozen_clips, sample_indices
from ix.features.images import clip_images, temporal_rgb
from ix.features.motion import paths
from ix.obs.runtime import ROOT, atomic_json, read_json


def contact_sheet(clip: Clip, destination: Path) -> None:
    evidence = read_json(paths(clip, 'motion')[1])
    box = evidence['fov']['box_xyxy']
    frames = clip_images(clip, 4, box)
    canvas = Image.new('RGB', (1280, 590), '#f5f5f5')
    draw = ImageDraw.Draw(canvas)
    title = f'{clip.video_id} | {clip.start}-{clip.stop} | anonymous class {clip.label}'
    draw.text((12, 8), title, fill='black')
    for index, (image, frame) in enumerate(zip(frames, sample_indices(clip.start, clip.stop, 4))):
        image = image.convert('RGB')
        image.thumbnail((312, 250))
        canvas.paste(image, (index * 320 + 4, 42))
        draw.text((index * 320 + 8, 25), f'frame {frame}', fill='black')
    composites = temporal_rgb(clip, box, 2)
    for index, image in enumerate(composites):
        image.thumbnail((312, 250))
        canvas.paste(image, (index * 320 + 4, 323))
        draw.text((index * 320 + 8, 302), 'Temporal RGB: previous / center / next', fill='black')
    for index in range(2):
        first = np.asarray(frames[index].resize((312, 250)))
        second = np.asarray(frames[index + 1].resize((312, 250)))
        flow = cv2.calcOpticalFlowFarneback(first, second, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        magnitude = np.linalg.norm(flow, axis=-1)
        scale = max(float(np.percentile(magnitude, 99)), 0.1)
        heat = cv2.applyColorMap(np.uint8(np.clip(magnitude / scale, 0, 1) * 255),
                                cv2.COLORMAP_TURBO)
        canvas.paste(Image.fromarray(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)),
                     ((index + 2) * 320 + 4, 323))
        draw.text(((index + 2) * 320 + 8, 302), 'Flow magnitude (display normalized)', fill='black')
    canvas.save(destination)


def build_pack() -> dict[str, Any]:
    train = [clip for clip in frozen_clips() if clip.role == 'train']
    folder = ROOT / 'outputs/v4_p01/label_review_pack'
    folder.mkdir(parents=True, exist_ok=True)
    transitions = np.zeros((6, 6), dtype=int)
    for video in sorted({clip.video_id for clip in train}):
        members = sorted([clip for clip in train if clip.video_id == video],
                         key=lambda clip: (clip.start, clip.stop))
        for first, second in zip(members[:-1], members[1:]):
            transitions[first.label, second.label] += 1
    stats = {}
    selections = []
    for label in range(6):
        members = sorted([clip for clip in train if clip.label == label],
                         key=lambda clip: (clip.length, clip.sample_id))
        lengths = np.array([clip.length for clip in members])
        sampled = [members[index] for index in np.unique(
            np.rint(np.linspace(0, len(members) - 1, min(80, len(members)))).astype(int)
        )]
        physical = []
        for clip in sampled:
            record = read_json(paths(clip, 'motion')[1])
            physical.extend(record['pair_evidence'])
        row = {'count': len(members), 'length_p10_p50_p90':
               np.percentile(lengths, [10, 50, 90]).tolist(),
               'under16_fraction': float(np.mean(lengths < 16)),
               'physical_sample_count': len(sampled),
               'flow_median_p10_p50_p90': np.percentile(
                   [item['flow_median'] for item in physical], [10, 50, 90]).tolist(),
               'mean_direction_histogram': np.mean(
                   [item['direction'] for item in physical], axis=0).tolist()}
        for field in ('residual_energy', 'area', 'slenderness'):
            row[field + '_p10_p50_p90'] = np.percentile(
                [item[field] for item in physical], [10, 50, 90]).tolist()
        directional = [item for item in physical
                       if item['flow_median'] > 0.01 and item['residual_energy'] > 0.002]
        dominant = Counter(int(np.argmax(item['direction'])) for item in directional)
        row['dominant_direction_counts_8bins'] = [dominant[index] for index in range(8)]
        row['direction_pairs_above_noise'] = len(directional)
        row['direction_pairs_below_noise'] = len(physical) - len(directional)
        row['direction_noise_rule'] = 'flow median >0.01 px, residual energy >0.002'
        stats[str(label)] = row
        # Five length strata, select best contrast inside each without class semantics.
        for number, group in enumerate(np.array_split(np.arange(len(members)), 5)):
            candidates = [members[int(index)] for index in group]
            def clarity(clip: Clip) -> float:
                fov = read_json(paths(clip, 'motion')[1])['fov']['box_xyxy']
                image = np.asarray(clip_images(clip, 1, fov)[0].resize((192, 192)))
                return float(cv2.Laplacian(image, cv2.CV_32F).var())
            shortlist = candidates[::max(1, len(candidates) // 8)][:8]
            clip = max(shortlist, key=clarity)
            name = f'class_{label}_{number + 1}_{clip.video_id}_{clip.start}-{clip.stop}.png'
            contact_sheet(clip, folder / name)
            selections.append({'sample_id': clip.sample_id, 'class_id': label,
                               'video_id': clip.video_id, 'start': clip.start, 'stop': clip.stop,
                               'image': name, 'proposed_name': '', 'motion_observation': '',
                               'confidence': '', 'reviewed': False})
    probabilities = transitions / np.maximum(transitions.sum(1, keepdims=True), 1)
    report = {'training_only': True, 'class_stats': stats,
              'class_counts': dict(Counter(clip.label for clip in train)),
              'transition_counts': transitions.tolist(),
              'transition_probabilities': probabilities.tolist(),
              'transition_definition': 'adjacent annotations in start-time order, gaps allowed',
              'warning': 'Anonymous labels remain unmapped until human review.'}
    atomic_json(folder / 'class_stats_and_transitions.json', report)
    template = folder / 'label_semantics_template.json'
    if not template.exists():
        atomic_json(template, {'classes': {str(label): {'name': '', 'reasoning': ''}
                                          for label in range(6)}, 'clips': selections})
    return report
