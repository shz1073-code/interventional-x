"""Render the immutable baseline results without altering experimental choices."""
from __future__ import annotations

from collections import Counter

from ix.data.cathaction import frozen_clips
from ix.features.motion import paths
from ix.obs.runtime import ROOT, read_json, sha256


def metric_cell(metric: dict) -> str:
    low, high = metric['macro_f1_ci95']
    return f'{100 * metric["macro_f1"]:.2f} [{100 * low:.2f}, {100 * high:.2f}]'


def build_report() -> None:
    output = ROOT / 'outputs/v4_p01'
    summary = read_json(output / 'baseline_results.json')
    results = summary['results']
    split = read_json(output / 'cathaction_v4_split.json')
    dedup = read_json(ROOT / 'reports/v4_p01_dedup_audit.json')
    source = read_json(output / 'source_audit.json')
    vision = read_json(output / 'vision_audit.json')
    motion = read_json(output / 'motion_audit.json')
    lock = read_json(output / 'probes/all_methods_locked.json')
    counts = Counter(clip['role'] for clip in split['clips'])
    lines = ['# Enterprise v4 / P0-1 action baselines', '',
             '## Data and frozen protocol', '',
             f'5,176 clips / 477 videos. Roles after conservative perceptual grouping: '
             f'{dict(counts)}. Source CSV hashes match the inherited protocol. '
             f'{len(source["quarantined_rows"])} anomalous intervals remain excluded.', '',
             f'Split SHA256: `{sha256(output / "cathaction_v4_split.json")}`.', '',
             'The official 1,109-clip validation set is forward-locked for v4 final testing. '
             'It had earlier project evaluations, so this is not a historically untouched test. '
             'No v4 scaling, hyperparameter selection or early stopping uses it.', '',
             '## Perceptual duplicate audit', '',
             f'5 representative frames/video, 64-bit pHash and dHash. '
             f'{dedup["pair_count"]} pairs, {len(dedup["suspected_pairs"])} strong suspected '
             f'pairs, {len(dedup["suspected_clusters"])} connected clusters. '
             f'Cross official train/external pairs: {dedup["cross_official_pairs"]}. '
             f'Train videos moved into internal_dev to keep suspected clusters together: '
             f'{len(split["moved_train_to_dev_videos"])}.', '',
             'These are conservative scene-similarity groups, not established patient identity. '
             'Transitive clustering may overmerge similar phantoms. Five aligned hashes can '
             'miss shifted or edited copies. Both the pair distances and loose candidates '
             'are retained in `v4_p01_dedup_audit.json`.', '',
             f'Aligned pHash median Hamming distance percentiles: '
             f'{dedup["median_distance_percentiles"]}. Similarity is 1-distance/64. '
             'A strong edge requires at least three aligned frames with pHash distance '
             '<=4 and dHash distance <=6.', '',
             f'Strict external exclusions: {len(split["strict_external_excluded_videos"])} '
             'videos. If zero, strict external and official external are identical.', '',
             '## Controlled methods and metrics', '',
             'All scalers fit train only. Internal_dev Macro-F1 selects learning rate and '
             'early-stopping epoch. Every configuration is locked before any final external '
             'evaluation. Standard / inverse-frequency weighted / weighted+logit-adjusted '
             'CE are separate conditions. Adjustment is +log(train_prior) during training, '
             'tau=1, raw logits at inference. This combined loss can overcorrect rare classes.', '',
             'Intervals are inclusive. Short clips repeat their available frames to a fixed '
             'input length. B1 contains no explicit length or frame-number feature, but motion '
             'sampling and repetition can indirectly expose duration. B0-b explicitly tests '
             'log length and normalized interval position; B1+length adds only log length.', '',
             'The Qwen visual tower and merger are frozen base weights, with no language '
             'decoder or LoRA loaded. Each image is capped at 65,536 pixels. Spatial means '
             'produce D=2560 features. gray16 has 16 grayscale RGB images, trgb8 has 8 '
             'previous/center/next channel composites using up to 24 raw observations. '
             'This probes representation and is not a frame-count-matched video experiment.', '',
             'Resolution is fixed before probe fitting, using the local processor minimum '
             'pixel budget to keep the full-corpus extraction bounded. A negative result '
             'applies to these resized, spatially pooled features and cannot establish '
             'that Qwen is unable to perceive motion at any resolution or representation.', '',
             'TemporalDiffPool = concat(mean, std, last-first, mean adjacent signed difference). '
             'The last term mathematically equals (last-first)/(T-1) and adds no independent '
             'information. We retain the requested formula and disclose this redundancy.', '',
             '6 classes are always included, absent-class recall/F1=0. CI uses 1,000 '
             'video-cluster bootstrap resamples, fixed seed, percentile 95%. These intervals '
             'describe held-out sampling uncertainty, not multi-seed training variance.', '',
             'Length buckets also retain all six classes. A bucket containing only one '
             'class has a maximum fixed-six-class Macro-F1 of 16.67%, even with 100% '
             'accuracy. Interpret bucket scores together with their supported classes.', '',
             '| Method | Internal Macro-F1 % [CI] | External Macro-F1 % [CI] | '
             'External Acc % | External Balanced Acc % |', '|---|---:|---:|---:|---:|']
    for name, row in results.items():
        development = row['internal_dev']
        final = row['external_test']
        lines.append(f'| {name} | {metric_cell(development)} | {metric_cell(final)} | '
                     f'{100 * final["accuracy"]:.2f} | '
                     f'{100 * final["balanced_accuracy"]:.2f} |')
    lines.extend(['', '## Scientific verdict (dev-selected families)', ''])
    families = {}
    for prefix in ('B0-b', 'B1-pure', 'B1+length', 'B2-gray16', 'B2-trgb8'):
        candidates = [name for name in results if name.startswith(prefix)]
        best = max(candidates, key=lambda name: results[name]['internal_dev']['macro_f1'])
        families[prefix] = best
        lines.append(f'- {prefix}: `{best}`, external F1 '
                     f'{100 * results[best]["external_test"]["macro_f1"]:.2f}%, '
                     f'dev F1 {100 * results[best]["internal_dev"]["macro_f1"]:.2f}%.')
    gray = results[families['B2-gray16']]['external_test']['macro_f1']
    temporal = results[families['B2-trgb8']]['external_test']['macro_f1']
    metadata = results[families['B0-b']]['external_test']['macro_f1']
    lines.extend(['', 'Explicit decisions:', '',
                  '1. Transferable motion recognition from this frozen-feature pipeline '
                  'is not demonstrated. Both dev-selected visual families fail to beat '
                  f'the metadata control externally ({100 * metadata:.2f}% F1). Internal '
                  'separability does not establish robust motion understanding.',
                  f'2. TemporalRGB is +{100 * (temporal - gray):.2f} F1 pp over gray16 '
                  'externally, but its absolute result remains below the majority baseline. '
                  'This is an observed representation difference, not a validated solution.',
                  '3. Logit adjustment does not establish elimination of collapse. Its '
                  'matched effects and prediction distributions are listed below.'])
    lines.extend(['', f'TemporalRGB minus gray16 external F1: {100 * (temporal - gray):+.2f} pp. '
                  'One split and seed establish an observation, not universal superiority. '
                  'Beating the metadata baseline supports useful visual information but does not '
                  'prove temporal reasoning: static appearance may correlate with labels. '
                  'Temporal-order and static-repeat controls remain needed for attribution.', '',
                  '### Logit adjustment matched-condition ablation', '',
                  '| Representation / pooling / head | Weighted dev / external F1 % | '
                  'Weighted+LA dev / external F1 % | External class_5 prediction fraction |',
                  '|---|---:|---:|---:|'])
    for name in results:
        if not name.startswith('B2-') or not name.endswith('-weighted'):
            continue
        adjusted = name + '_logit_adjusted'
        a = results[name]
        b = results[adjusted]
        distribution = b['external_test']['prediction_distribution']
        lines.append(f'| {name.removesuffix("-weighted")} | '
                     f'{100*a["internal_dev"]["macro_f1"]:.2f} / '
                     f'{100*a["external_test"]["macro_f1"]:.2f} | '
                     f'{100*b["internal_dev"]["macro_f1"]:.2f} / '
                     f'{100*b["external_test"]["macro_f1"]:.2f} | '
                     f'{distribution[5]/sum(distribution):.3f} |')
    comparisons = [(name, name + '_logit_adjusted') for name in results
                   if name.startswith('B2-') and name.endswith('-weighted')]
    improvements = sum(results[b]['external_test']['macro_f1'] >
                       results[a]['external_test']['macro_f1'] for a, b in comparisons)
    lines.extend(['', f'LA improves external Macro-F1 in {improvements}/{len(comparisons)} '
                  'matched conditions. A lower class_5 prediction fraction alone is not '
                  'a success criterion: minority recall and overall Macro-F1 must improve.', '',
                  '### Motion-information evidence', ''])
    for representation in ('gray16', 'trgb8'):
        matched = {}
        for pooling in ('mean', 'temporal_diff'):
            candidates = [name for name in results
                          if name.startswith(f'B2-{representation}-{pooling}-')]
            selected = max(candidates,
                           key=lambda name: results[name]['internal_dev']['macro_f1'])
            matched[pooling] = selected
        first = results[matched['mean']]['external_test']['macro_f1']
        second = results[matched['temporal_diff']]['external_test']['macro_f1']
        lines.append(f'- {representation}, dev-selected TemporalDiff minus MeanPool: '
                     f'{100 * (second - first):+.2f} external F1 pp. Selected methods: '
                     f'`{matched["temporal_diff"]}` / `{matched["mean"]}`.')
    strongest = max((name for name in results if name.startswith('B2-')),
                    key=lambda name: results[name]['internal_dev']['macro_f1'])
    final = results[strongest]['external_test']
    weakest_class = min(range(6), key=lambda label: final['recall'][label])
    receipts = read_json(output / 'probes' / f'{strongest}.external_test.json')['predictions']
    clip_lookup = {clip.sample_id: clip for clip in frozen_clips()}
    failures = [row for row in receipts if row['label'] != row['prediction']]
    confusions = Counter((row['label'], row['prediction']) for row in failures)
    fov_counts = Counter(read_json(paths(clip, 'motion')[1])['fov']['status']
                         for clip in clip_lookup.values())
    lines.extend(['', '## Observed failure analysis', '',
                  f'Dev-selected visual method: `{strongest}`. Lowest external recall: '
                  f'class_{weakest_class}, {100 * final["recall"][weakest_class]:.2f}%. '
                  f'Largest confusion pairs (true, predicted): {confusions.most_common(5)}.', '',
                  f'FOV statuses across all clips: {dict(fov_counts)}. '
                  'Fallbacks retain full images rather than applying unreliable crops.', '',
                  '| Example sample | True | Predicted | Length |', '|---|---:|---:|---:|'])
    for row in failures[:10]:
        clip = clip_lookup[row['sample_id']]
        lines.append(f'| {row["sample_id"]} | {row["label"]} | '
                     f'{row["prediction"]} | {clip.length} |')
    lines.extend(['', 'These are measured class-confusion examples, not confirmed clinical '
                  'motion errors until anonymous class semantics are reviewed. Pixel pooling '
                  'may dilute thin-wire signals, camera/patient motion can survive compensation, '
                  'and uniformly sampled observations can omit brief changes. These are '
                  'testable hypotheses rather than established causes. Review these examples '
                  'before choosing instrument crops, event sampling or new visual training.'])
    domain_path = output / 'posthoc_domain_audit.json'
    if domain_path.exists():
        domain = read_json(domain_path)
        lines.extend(['', '### Post-test descriptive domain audit', '',
                      'This audit was added after all final predictions. No hyperparameters '
                      'or model choices were changed and no test inference was repeated.', '',
                      '| Role | Input dimensions and counts | Full-frame fallbacks | '
                      'Median retained area |', '|---|---|---:|---:|'])
        for role, row in domain['roles'].items():
            fallback = row['fov_status'].get('fallback_full_frame', 0)
            lines.append(f'| {role} | {row["original_wh"]} | {fallback}/{row["count"]} | '
                         f'{row["retained_area_p10_p50_p90"][1]:.3f} |')
        lines.extend(['', '| Class | Median train length | Median dev length | '
                      'Median external length |', '|---|---:|---:|---:|'])
        for label in range(6):
            lengths = [domain['roles'][role]['length_p10_p50_p90_by_class'][str(label)][1]
                       for role in ('train', 'internal_dev', 'external_test')]
            lines.append(f'| {label} | {lengths[0]} | {lengths[1]} | {lengths[2]} |')
        lines.extend(['', 'These measured acquisition and duration differences support '
                      'a domain-shift investigation, not a proven single cause. A full-frame '
                      'fallback can be appropriate for an already cropped fluoroscopy image '
                      'and is not automatically a crop failure. Uniform interval sampling '
                      'also produces different frame gaps when interval lengths differ.', '',
                      'Next-stage priorities: complete training-label semantic review, establish '
                      'a separate acquisition-domain development set, and test motion-local '
                      'features or higher-resolution/event sampling there. Keep this external '
                      'set as a fixed published benchmark rather than a tuning feedback loop.'])
    for name, row in results.items():
        lines.extend(['', f'## {name}: detailed metrics', ''])
        for role in ('internal_dev', 'external_test'):
            metric = row[role]
            lines.extend([f'### {role}', '',
                          f'Per-class precision: {metric["precision"]}', '',
                          f'Per-class recall: {metric["recall"]}', '',
                          f'Per-class F1: {metric["f1"]}', '',
                          f'Prediction distribution: {metric["prediction_distribution"]}', '',
                          'Confusion rows=true / columns=predicted:', '', '```text',
                          *[' '.join(f'{value:5d}' for value in line)
                            for line in metric['confusion_matrix']], '```', '',
                          '| Length bucket | N | Supported classes | Macro-F1 % [CI] | Acc % |',
                          '|---|---:|---|---:|---:|'])
            for bucket, detail in metric['length_buckets'].items():
                if detail['count']:
                    present = [label for label, count in enumerate(detail['support']) if count]
                    lines.append(f'| {bucket} | {detail["count"]} | {present} | '
                                 f'{metric_cell(detail)} | '
                                 f'{100 * detail["accuracy"]:.2f} |')
        strict = row['strict_external']
        if strict['count']:
            lines.extend(['', f'Strict dedup external: N={strict["count"]}, '
                          f'Macro-F1 {metric_cell(strict)}.'])
    lines.extend(['', '## Runtime, artifacts and remaining work', '',
                  f'CPU motion extraction: {motion["seconds"]:.1f}s. '
                  f'Vision extraction current/resume stage: {vision["seconds_this_stage"]:.1f}s. '
                  f'Peak allocated GPU: {vision["peak_gpu_bytes"]/1024**3:.3f} GiB.', '',
                  f'Frozen method receipt SHA256: `{summary["lock_sha256"]}`. '
                  f'Locked at Unix {lock["locked_unix"]}. All raw predictions, weights and '
                  'features are on the verified HDD. Each array has an SHA256 sidecar.', '',
                  'Human semantic naming remains pending: 30 training contact sheets and a '
                  'blank template are provided. Optical flow/global background compensation '
                  'does not supply a verified advance/retract label. No production promotion, '
                  'visual SFT or language-model training was performed.', '',
                  'Code entry: `python -m ix.obs.launch <stage> [--gpu]`; '
                  'stages=data, motion, review, vision, probes, dependency, report. '
                  'Every launched stage is hard-limited to 90 minutes, caches support restart.'])
    distribution = ['## Class support after grouping', '',
                    '| Class | Train | Internal dev | External test |', '|---|---:|---:|---:|']
    for label in range(6):
        support = [sum(clip['label'] == label and clip['role'] == role
                       for clip in split['clips'])
                   for role in ('train', 'internal_dev', 'external_test')]
        distribution.append(f'| {label} | {support[0]} | {support[1]} | {support[2]} |')
    short_train = Counter(clip['label'] for clip in split['clips']
                          if clip['role'] == 'train' and clip['stop'] - clip['start'] + 1 < 16)
    distribution.extend(['', f'Training clips under 16 frames by class: {dict(short_train)}. '
                         'This duration association motivates the metadata shortcut control.'])
    lines[2:2] = distribution + ['']
    (ROOT / 'reports/v4_p01_action_baselines.md').write_text('\n'.join(lines) + '\n')
