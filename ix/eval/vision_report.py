"""P0-1B complete staircase report and source/cache/boundary delivery audit."""
from __future__ import annotations

from dataclasses import dataclass
import subprocess
from typing import Any

import numpy as np

from ix.data.cpu_protocol import cpu_clips
from ix.eval.paired_comparison import paired_delta
from ix.features.vlm_vision import KINDS, OUTPUT, feature_paths, load_feature
from ix.obs.cpu_runtime import snapshot_v32
from ix.obs.runtime import ROOT, atomic_json, boundaries, read_json, sha256
from ix.train.action_probe import evaluate_clips


@dataclass(frozen=True)
class ReportConfig:
    report_name: str = 'v4_p01b_vision_probes.md'


def metric_cell(row: dict[str, Any]) -> str:
    if not row.get('count'):
        return 'empty subset'
    low, high = row['macro_f1_ci95']
    return f'{row["macro_f1"] * 100:.2f} [{low * 100:.2f}, {high * 100:.2f}]'


def staircase() -> dict[str, Any]:
    clips = cpu_clips()
    dev = [clip for clip in clips if clip.role == 'internal_dev']
    clean_ids = set(read_json(OUTPUT / 'internal_dev_clean.json')['clean_dev_sample_ids'])
    mask = np.array([clip.sample_id in clean_ids for clip in dev])
    baseline = read_json(ROOT / 'outputs/v4_p01a/baseline_results.json')['results']
    locked = read_json(ROOT / 'outputs/v4_p01a/baselines/all_methods_locked.json')['methods']
    results = {}
    for name, row in baseline.items():
        prediction = np.asarray(locked[name]['dev_predictions'])
        results[name] = {key: row[key] for key in ('internal_dev', 'external_test')}
        results[name]['internal_dev_clean'] = evaluate_clips(
            [clip for clip in dev if clip.sample_id in clean_ids], prediction[mask])
    results.update(read_json(OUTPUT / 'probe_results.json')['groups'])
    atomic_json(OUTPUT / 'staircase_results.json', results)
    return results


def extraction_audit() -> dict[str, Any]:
    clips = cpu_clips()
    result = {}
    for kind in KINDS:
        shards = [read_json(path) for path in sorted((OUTPUT / 'vision_shards' / kind).glob('*'))]
        records = []
        for clip in clips:
            array = load_feature(clip, kind)
            path, sidecar = feature_paths(clip, kind)
            record = read_json(sidecar)
            records.append({'sample_id': clip.sample_id, 'path': str(path),
                            'shape': list(array.shape), 'sha256': record['sha256'],
                            'bytes': path.stat().st_size})
        atomic_json(OUTPUT / f'{kind}.sha256_manifest.json', records)
        seconds = sum(row['elapsed_seconds'] for row in shards)
        result[kind] = {'clips': len(clips), 'arrays': len(records),
                        'shape': records[0]['shape'], 'dtype': 'float16',
                        'seconds_including_model_load_and_checks': seconds,
                        'clips_per_second': len(clips) / seconds,
                        'gpu_forward_seconds': sum(row['gpu_forward_seconds'] for row in shards),
                        'peak_gpu_allocated_bytes': max(row['peak_gpu_allocated_bytes']
                                                       for row in shards),
                        'peak_gpu_reserved_bytes': max(row['peak_gpu_reserved_bytes']
                                                      for row in shards),
                        'cache_bytes': sum(row['bytes'] for row in records),
                        'manifest_sha256': sha256(OUTPUT / f'{kind}.sha256_manifest.json')}
    atomic_json(OUTPUT / 'extraction_audit.json', result)
    return result


def detail(lines: list[str], name: str, row: dict[str, Any]) -> None:
    lines.extend([f'## {name} 完整细分指标', ''])
    for role in ('internal_dev', 'internal_dev_clean', 'external_test'):
        metric = row[role]
        lines.extend([f'### {role}', '', f'N={metric.get("count", 0)}；'
                      f'Macro-F1 % [95% CI]：{metric_cell(metric)}。', ''])
        if not metric.get('count'):
            continue
        lines.extend([f'Video 数={metric["videos"]}；'
                      f'缺失类别={metric["missing_classes"]}；'
                      f'Accuracy={metric["accuracy"] * 100:.2f}%；'
                      f'Balanced Accuracy={metric["balanced_accuracy"] * 100:.2f}%；'
                      f'class_5 预测占比={metric["prediction_proportions"][5] * 100:.2f}%。', ''])
        lines.extend(['| 类别 | Precision | Recall | F1 | 预测占比 |',
                      '|---|---:|---:|---:|---:|'])
        for index in range(6):
            lines.append(f'| class_{index} | {metric["precision"][index]:.4f} | '
                         f'{metric["recall"][index]:.4f} | {metric["f1"][index]:.4f} | '
                         f'{metric["prediction_proportions"][index]:.4f} |')
        lines.extend(['', '混淆矩阵：行=真值，列=预测；class_0..class_5。', '', '```text'])
        lines.extend(' '.join(f'{value:5d}' for value in values)
                     for values in metric['confusion_matrix'])
        lines.extend(['```', '', '| 长度桶 | N | Macro-F1 % [95% CI] | 缺失类别 |',
                      '|---|---:|---|---|'])
        for bucket, value in metric['length_buckets'].items():
            lines.append(f'| {bucket} | {value["count"]} | {metric_cell(value)} | '
                         f'{value.get("missing_classes", [])} |')
        lines.append('')


def findings(metrics: dict[str, Any], groups: dict[str, Any], paired: dict[str, Any]
              ) -> list[str]:
    lines = ['## 四项科学结论', '']
    supported = []
    for kind in ('gray16', 'trgb8'):
        name = f'B2-{kind}-MeanPool -> B2-{kind}-DiffOnlyPool'
        baseline_name = f'B0-a -> B2-{kind}-DiffOnlyPool'
        if (paired[name]['delta_ci95'][0] > 0 and
                paired[baseline_name]['delta_ci95'][0] > 0 and
                metrics[f'B2-{kind}-DiffOnlyPool']['external_test']['balanced_accuracy'] > 1 / 6):
            supported.append(kind)
    if supported:
        lines.append('1. 冻结视觉变化特征：' + '、'.join(supported) +
                     ' 的 DiffOnly 相比 MeanPool 外部 F1 配对差值 CI 下界大于 0，'
                     '支持当前配置中的变化描述子带来跨源预测增益；'
                     '该比较同时包含各组独立 dev 选参，不能解释为已验证器械运动语义。')
    else:
        lines.append('1. 冻结视觉变化特征：以同时稳定超过 MeanPool 与多数类下限、'
                     '且六类 Balanced Accuracy 高于 1/6 为判据，'
                     '本轮没有验证出可用于六类区分的稳定跨源运动信号。'
                     '仅超过已失效的 MeanPool 不能证明运动识别成立。')
    normalized = sum(row['preprocessing'] == 'frame_l2_norm' for row in groups.values())
    lines.append(f'2. 抗域偏移：六组中 {normalized} 组由 dev 选中 frame_l2_norm。'
                 'DiffOnly 的外部增减及 class_5 占比见总表；'
                 '每组仅盲测一个 dev 赢家，因此不能分离归一化、分类头和 tau '
                 '各自对外部成绩的因果贡献。没有用外部集追加搜索。')
    positive = 0
    negative = 0
    higher = 0
    for pooling in ('MeanPool', 'TemporalDiffPool', 'DiffOnlyPool'):
        row = paired[f'B2-gray16-{pooling} -> B2-trgb8-{pooling}']
        higher += row['macro_f1_delta'] > 0
        positive += row['delta_ci95'][0] > 0
        negative += row['delta_ci95'][1] < 0
    lines.append(f'3. Temporal RGB 收益：三种聚合中 {higher} 组外部点估计高于灰度，'
                 f'{positive} 组配对差值 CI 全部大于 0，{negative} 组全部小于 0。'
                 '这是本轮锁定配置下的端到端结果；源观测最多 24 vs 16，'
                 '不等同于相同源帧预算下的编码优劣。')
    for pooling in ('MeanPool', 'TemporalDiffPool', 'DiffOnlyPool'):
        row = metrics[f'B2-trgb8-{pooling}']['external_test']
        if max(row['recall'][:5]) == 0:
            lines.append(f'   TRGB {pooling} 的 class_0..class_4 Recall 全为 0；'
                         '即使相对某个失败基线的 F1 增加，也不能解释为有效六类动作识别。')
    lines.extend(['4. tau：固定赢家权重，仅在 dev 比较 tau=0 与选定 tau：', '',
                  '| 组 | 选定 tau | dev F1 增量 pp | class_5 预测变化 pp |',
                  '|---|---:|---:|---:|'])
    for name, row in read_json(OUTPUT / 'probe_results.json')['groups'].items():
        tau = groups[name]['tau']
        diagnostics = row['fixed_checkpoint_dev_tau_diagnostics']
        base = diagnostics['0.0']
        chosen = diagnostics[str(tau)]
        delta = chosen['macro_f1'] - base['macro_f1']
        majority_delta = (chosen['class5_prediction_fraction'] -
                          base['class5_prediction_fraction'])
        lines.append(f'| {name} | {tau} | {delta * 100:+.2f} | '
                     f'{majority_delta * 100:+.2f} |')
    lines.extend(['', 'tau=0 表示 dev 选择不加先验校正；正 tau 的目的为降低多数类相对优势，'
                  '是否改善 F1 由同权重 dev 对照说明。外部仅汇报选定 tau，'
                  '不重新评估其他 tau 后反选。', ''])
    return lines


def acceptance() -> dict[str, Any]:
    before = read_json(OUTPUT / 'initial_boundary.json')
    after = boundaries()
    assert before['production'] == after['production']
    assert after['http_status'] == 200
    assert snapshot_v32() == read_json(OUTPUT / 'v32_preservation.json')
    for name, digest in read_json(OUTPUT / 'p01a_preservation.json').items():
        assert sha256(ROOT / name) == digest
    assert read_json(OUTPUT / 'pytest_result.json')['passed']
    lock = OUTPUT / 'probes/all_groups_locked.json'
    locked = read_json(lock)
    assert locked['no_external_selection'] and not locked['clean_dev_used_for_selection']
    for name in locked['groups']:
        receipt = read_json(OUTPUT / 'probes' / f'{name}.external_predictions_once.json')
        assert receipt['lock_sha256'] == sha256(lock)
        assert receipt['inference_attempts'] == 1 and len(receipt['predictions']) == 1109
        assert receipt['created_unix'] >= locked['locked_unix']
    assert read_json(OUTPUT / 'vision_encoder_audit.json')['trainable_parameters'] == 0
    style = subprocess.run(['/usr/bin/python3', 'scripts/check_ix_style.py'],
                           capture_output=True, text=True, timeout=60)
    (OUTPUT / 'style.log').write_text(style.stdout + style.stderr)
    assert style.returncode == 0
    result = {'status': 'passed', 'boundaries': after, 'v32_preserved': True,
              'language_decoder_loaded': False, 'lora_training_started': False,
              'external_single_predictions_per_group': 6, 'p01a_outputs_preserved': True,
              'p01b_scope': 'frozen vision plus supervised lightweight heads'}
    atomic_json(OUTPUT / 'completion_audit.json', result)
    return result


def write_report(config: ReportConfig = ReportConfig()) -> None:
    metrics = staircase()
    extraction = extraction_audit()
    audit = read_json(OUTPUT / 'vision_encoder_audit.json')
    review = read_json(ROOT / 'reports/v4_p01b_embedding_dedup_review.json')
    groups = read_json(OUTPUT / 'probes/all_groups_locked.json')['groups']
    lines = ['# Enterprise v4 / P0-1B 冻结视觉特征与时序探针验收报告', '',
             '原始 train/internal_dev/external_test=3296/771/1109，video_id 两两不交。'
             '本轮没有更换视觉权重，没有语言层前向或 LoRA 训练。', '',
             '## 真实视觉架构与输入口径', '',
             f'视觉塔 `{audit["vision_class"]}`，参数 {audit["vision_parameters"]:,}，'
             f'可训练视觉参数 {audit["trainable_parameters"]}；输出维度 D={audit["D"]}。'
             f' temporal_patch_size={audit["temporal_patch_size"]}，'
             f'spatial_merge_size={audit["spatial_merge_size"]}。', '',
             '只加载原始 model.visual 权重，严格匹配视觉塔及 merger；BF16、'
             'torch.inference_mode、空间 token 均值池化，再保存 FP16。'
             '每张图像独立接口 grid_t=1；单张图像的时间 patch 由处理器复制自身，'
             '没有跨相邻输入帧卷积，也没有插值伪造帧维。短片段允许采样索引重复；'
             '完全相同的输入像素复用确定性编码结果，不虚构新的源帧。', '',
             f'原生视频单次烟测：{audit["native_video_smoke"]}。'
             '原生接口烟测不构成第三套全量实验，空间网格差异以审计原值为准。', '',
             '两套提取都先应用 P0-1A 固定 effective_box_xyxy（含四边 5% 内缩）。'
             'gray16 是均匀 16 张灰度转 RGB；trgb8 将每子窗开始/中间/结束三帧'
             '按 enterprise_multimodal 的安全平移补偿及亮度中位数校正合成。'
             'Temporal RGB 用到最多 24 个源时刻，与 16 帧不是等观测数对照。'
             '灰度 MeanPool 是无序外观基线；TRGB MeanPool 的单张图已编码三时刻，'
             '不能将其称为完全不含时序信息的基线。', '',
             '| 表示 | 形状 | clips | 总耗时 s | clips/s | 峰值 allocated GiB | 缓存 MiB |',
             '|---|---|---:|---:|---:|---:|---:|']
    for kind, row in extraction.items():
        lines.append(f'| {kind} | {row["shape"]} | {row["clips"]} | '
                     f'{row["seconds_including_model_load_and_checks"]:.1f} | '
                     f'{row["clips_per_second"]:.3f} | '
                     f'{row["peak_gpu_allocated_bytes"] / 2**30:.3f} | '
                     f'{row["cache_bytes"] / 2**20:.1f} |')
    lines.extend(['', '总耗时按独立表示的实际分片计时求和，包含每片模型加载与缓存校验；'
                  '逐数组 SHA256 清单和 allocated/reserved 峰值见 extraction_audit.json。', '',
                  '## 视觉嵌入候选复核与敏感性子集', '',
                  '视频向量为其所有片段的帧均值再等权均值，最后 L2 归一化。'
                  '余弦值与 pHash 都是相似性证据，不能单凭阈值证明同一患者/同一原视频。', '',
                  f'联合哈希 ≤6 候选：{review["joint_le6"]}', '',
                  f'联合哈希 ≤8 候选：{review["joint_le8"]}', '',
                  'internal_dev_clean 固定规则为 pHash≤6 且 dHash≤6 且 cosine≥0.995，'
                  '仅移除与训练视频满足该规则的 dev 视频，不改主划分、不重新拟合或选参。', '',
                  f'剔除 dev 视频 {len(review["clean_dev"]["removed_dev_video_ids"])} 个，'
                  f'保留片段 {review["clean_dev"]["clean_dev_count"]}/771。', '',
                  '| Train video | External video | Cosine |', '|---|---|---:|'])
    for pair in review['train_external_top20']:
        lines.append(f'| {pair["train_video"]} | {pair["external_video"]} | '
                     f'{pair["cosine"]:.8f} |')
    lines.extend(['', f'全 train/external 对数：{review["train_external_pair_count"]}。'
                  '上述 top20 均没有 P0-1A 联合哈希≤8 证据；高余弦不能单独定案，'
                  '本轮不据此删除外部样本。', '',
                  '## 预注册探针与选择口径', '',
                  '每组 raw/frame_l2_norm × Linear/MLP × standard/balanced，共 8 次拟合；'
                  '每次拟合仅用 train，100 epoch 上限、15 epoch patience，'
                  '每 epoch 对 dev 搜索 tau={0,0.5,1}，各 tau 保留其最优 epoch，'
                  '任何 tau 改善都会重置 patience。48 次拟合、144 个 tau 候选。'
                  '固定 seed=42、AdamW lr=0.001、weight_decay=0.01、batch=256；'
                  'MLP 为 LayerNorm → Linear(128) → GELU → Dropout(0.3) → Linear(6)。', '',
                  'raw 使用 train 标准化；frame_l2_norm 先对每帧向量单位化，再聚合，'
                  '同样仅用 train 拟合标准化。TemporalDiffPool 为 mean/std/last-first/'
                  'mean_abs_adjacent_diff/mean_signed_adjacent_diff；DiffOnlyPool 去掉 mean。'
                  'mean_signed_adjacent_diff = (last-first)/(T-1)，存在数学冗余，'
                  '按指令保留，不将维度增加解释为独立信息增加。', '',
                  'Logit Adjustment 明确为推理时 logits - tau*log(train_prior)，'
                  'tau=0 不校正，正 tau 降低多数类相对优势；不是训练 loss 加 log prior。'
                  '损失权重 balanced 为 1/(6*pi)。同分按预设顺序取先出现者。', '',
                  '所有六组选择先写入统一锁定文件，再执行各组唯一外部预测。'
                  'clean dev 仅作敏感性汇报，不参与选参；tau 诊断仅在 dev 计算。', '',
                  '| B2 组 | 预处理 | 头 | 损失权重 | tau | epoch |',
                  '|---|---|---|---|---:|---:|'])
    for name, row in groups.items():
        lines.append(f'| {name} | {row["preprocessing"]} | {row["head"]} | '
                     f'{row["loss"]} | {row["tau"]} | {row["epoch"]} |')
    lines.extend(['', '## B0/B1/B2 完整阶梯对照', '',
                  '固定六类 Macro-F1；CI 为 1000 次按 video_id 聚类 Bootstrap。'
                  '缺类长度桶仍按全部六类计算，另列缺类名称。', '',
                  '| 方法 | internal F1 % [CI] | clean F1 % [CI] | external F1 % [CI] | '
                  'external Balanced Acc % | external class_5 预测 % |',
                  '|---|---|---|---|---:|---:|'])
    for name, row in metrics.items():
        external = row['external_test']
        lines.append(f'| {name} | {metric_cell(row["internal_dev"])} | '
                     f'{metric_cell(row["internal_dev_clean"])} | {metric_cell(external)} | '
                     f'{external["balanced_accuracy"] * 100:.2f} | '
                     f'{external["prediction_proportions"][5] * 100:.2f} |')
    lines.extend(['', '## dev 网格消融（外部集未用于反选）', '',
                  '| 组 | 预处理 | 头 | 损失 | tau | dev F1 % | epoch |',
                  '|---|---|---|---|---:|---:|---:|'])
    for name, row in groups.items():
        for trial in row['trials']:
            lines.append(f'| {name} | {trial["preprocessing"]} | {trial["head"]} | '
                         f'{trial["loss"]} | {trial["tau"]} | '
                         f'{trial["dev_macro_f1"] * 100:.2f} | {trial["epoch"]} |')
    lines.extend(['', '## 固定赢家 checkpoint 的 dev tau 诊断', '',
                  '| 组 | tau | dev F1 % | class_5 预测 % |', '|---|---:|---:|---:|'])
    for name, row in read_json(OUTPUT / 'probe_results.json')['groups'].items():
        for tau, diagnostic in row['fixed_checkpoint_dev_tau_diagnostics'].items():
            lines.append(f'| {name} | {tau} | {diagnostic["macro_f1"] * 100:.2f} | '
                         f'{diagnostic["class5_prediction_fraction"] * 100:.2f} |')
    lines.extend(['', '## 客观判决', ''])
    majority = metrics['B0-a']['external_test']['macro_f1']
    for representation in ('gray16', 'trgb8'):
        mean = metrics[f'B2-{representation}-MeanPool']['external_test']
        temporal = metrics[f'B2-{representation}-TemporalDiffPool']['external_test']
        motion = metrics[f'B2-{representation}-DiffOnlyPool']['external_test']
        lines.append(f'- {representation}：外部 Mean/TemporalDiff/DiffOnly F1 为 '
                     f'{mean["macro_f1"] * 100:.2f}/{temporal["macro_f1"] * 100:.2f}/'
                     f'{motion["macro_f1"] * 100:.2f}%；DiffOnly 相比多数类差 '
                     f'{(motion["macro_f1"] - majority) * 100:+.2f} 个百分点，'
                     f'相比 MeanPool 差 {(motion["macro_f1"] - mean["macro_f1"]) * 100:+.2f}。')
    lines.extend(['', '这些是独立 dev 选择配置的最终跨源成绩，不能仅因包含差分就断言'
                  '模型学到了器械推进/回撤；需结合每类召回、class_5 占比及 CI 判断。'
                  '若 DiffOnly 未超越静态 MeanPool，则本轮没有给出差分带来稳定跨源增益的证据。'
                  'frame_l2_norm 的 dev 网格结果与最终选择已完整列出；由于每组仅盲测'
                  '唯一 dev 赢家，不能从本轮六个外部结果单独归因预处理的跨域效果。', '',
                  'Temporal RGB 与灰度的匹配聚合对比见下表，正值表示 Temporal RGB 更高。', '',
                  '| 聚合 | TRGB - gray internal F1 pp | TRGB - gray external F1 pp |',
                  '|---|---:|---:|'])
    for pooling in ('MeanPool', 'TemporalDiffPool', 'DiffOnlyPool'):
        gray = metrics[f'B2-gray16-{pooling}']
        color = metrics[f'B2-trgb8-{pooling}']
        internal_delta = color['internal_dev']['macro_f1'] - gray['internal_dev']['macro_f1']
        external_delta = color['external_test']['macro_f1'] - gray['external_test']['macro_f1']
        lines.append(f'| {pooling} | {internal_delta * 100:+.2f} | '
                     f'{external_delta * 100:+.2f} |')
    clips = [clip for clip in cpu_clips() if clip.role == 'external_test']
    comparisons = {}
    lines.extend(['', '冻结结果的配对 video-cluster Bootstrap 差值（后者减前者），'
                  '仅作终局比较，不用于改配置。', '',
                  '| 外部比较 | F1 差 pp [95% CI] |', '|---|---|'])
    pairs = [(f'B2-gray16-{pooling}', f'B2-trgb8-{pooling}')
             for pooling in ('MeanPool', 'TemporalDiffPool', 'DiffOnlyPool')]
    pairs.extend((f'B2-{kind}-MeanPool', f'B2-{kind}-DiffOnlyPool')
                 for kind in ('gray16', 'trgb8'))
    pairs.extend(('B0-a', f'B2-{kind}-DiffOnlyPool') for kind in ('gray16', 'trgb8'))
    primary = read_json(OUTPUT / 'probes/all_groups_locked.json')['primary_dev_winner']
    pairs.append(('B1+meta', primary))
    for first, second in pairs:
        predictions = []
        for name in (first, second):
            folder = OUTPUT / 'probes' if name.startswith('B2-') else \
                ROOT / 'outputs/v4_p01a/baselines'
            saved = read_json(folder / f'{name}.external_predictions_once.json')
            assert saved['sample_ids'] == [clip.sample_id for clip in clips]
            predictions.append(np.asarray(saved['predictions']))
        delta = paired_delta(np.array([clip.label for clip in clips]), *predictions,
                              np.array([clip.video_id for clip in clips]))
        name = f'{first} -> {second}'
        comparisons[name] = delta
        low, high = delta['delta_ci95']
        lines.append(f'| {name} | {delta["macro_f1_delta"] * 100:+.2f} '
                     f'[{low * 100:+.2f}, {high * 100:+.2f}] |')
    atomic_json(OUTPUT / 'paired_comparisons.json', comparisons)
    lines.extend(findings(metrics, groups, comparisons))
    lines.extend(['', '差值是描述性结果，不是等源帧数或相同头/超参的严格编码因果效应。'
                  'tau 的多数类抑制效果使用同一赢家权重在 dev 的诊断表判断，'
                  '没有用外部集重新搜索 tau。旧项目历史上已评估官方 validation；'
                  '本轮盲测指所有本轮配置前瞻锁定后才生成预测。', ''])
    for name, row in metrics.items():
        detail(lines, name, row)
    result = acceptance()
    lines.extend(['## 验收与停止点', '', f'边界验收：{result}。', '',
                  '不启动 P0-2 LoRA。报告及特征全部位于 UUID 校验 HDD。', ''])
    delivery = OUTPUT / 'final_delivery_checks.json'
    if delivery.exists():
        check = read_json(delivery)
        lines.extend([f'最终 pytest：{check["tests_passed"]} passed；风格违规 0；'
                      f'GPU compute PIDs={check["gpu_after"]["compute_pids"]!r}；'
                      f'空闲显存 {check["gpu_after"]["free_mib"]} MiB；'
                      f'SSD 可用 {check["boundary"]["ssd_free_bytes"] / 2**30:.2f} GiB。', ''])
    (ROOT / 'reports' / config.report_name).write_text('\n'.join(lines))
    print(f'Report written: reports/{config.report_name}. Host boundary acceptance passed.',
          flush=True)


if __name__ == '__main__':
    write_report()
