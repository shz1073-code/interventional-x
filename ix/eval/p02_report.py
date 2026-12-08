"""Frozen-observability, independent rig/official models and measured Pareto delivery."""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from ix.data.observability import OUTPUT
from ix.data.cpu_protocol import cpu_clips
from ix.obs.cpu_runtime import snapshot_v32
from ix.obs.runtime import ROOT, atomic_json, boundaries, gpu_ready, read_json, sha256
from ix.train.temporal_heads import BUDGETS, HEADS, metrics, split_clips


@dataclass(frozen=True)
class ReportConfig:
    name: str = 'v4_p02_observability_and_pareto.md'


def choose_fast_tier(rows: list[dict[str, Any]], dev_gap: float = 0.02) -> dict[str, Any]:
    candidates = [row for row in rows if row['protocol'] == 'cluster' and
                   row['kind'] == 'frozen_head' and row['peak_vram_gib'] <= 18]
    best = max(row['dev_macro_f1'] for row in candidates)
    near = [row for row in candidates if row['dev_macro_f1'] >= best - dev_gap]
    return min(near, key=lambda row: row['latency_p50_ms'])


def resolution_audit() -> dict[str, Any]:
    """Read source headers for description only, never fitting a transform."""
    from PIL import Image

    clips = cpu_clips()
    sizes = {}
    for clip in clips:
        if clip.video_id not in sizes:
            with Image.open(clip.frame_path(clip.start)) as image:
                sizes[clip.video_id] = f'{image.width}x{image.height}'
    result = {}
    for role in ('train', 'internal_dev', 'external_test'):
        members = [clip for clip in clips if clip.role == role]
        videos = {clip.video_id for clip in members}
        result[role] = {'videos': dict(Counter(sizes[video] for video in videos)),
                        'clips': dict(Counter(sizes[clip.video_id] for clip in members))}
    atomic_json(OUTPUT / 'source_resolution_audit.json', result)
    return result


def outcome_summary(results: dict[str, Any]) -> list[str]:
    lines = ['## 已锁定候选的主要结果', '']
    for protocol, title in (('cluster', '严格跨机位'), ('official', '官方原划分')):
        names = [name for name in results if name.startswith(f'{protocol}__')]
        heads = [name for name in names if '__B' not in name]
        closed = [name for name in names if '__B' in name]
        head_name = max(heads, key=lambda name: results[name]['dev']['macro_f1'])
        closed_name = max(closed, key=lambda name: results[name]['dev']['macro_f1'])
        head = results[head_name]
        lora = results[closed_name]
        lines.extend([f'{title}：按 dev 选中的轻量头为 `{head_name}`，dev '
                      f'{head["dev"]["macro_f1"] * 100:.2f}%，test {cell(head["test"])}；'
                      f'按 dev 选中的闭集 LoRA 为 `{closed_name}`，dev '
                      f'{lora["dev"]["macro_f1"] * 100:.2f}%，test {cell(lora["test"])}。', ''])
        if protocol == 'official':
            lines.extend([f'对应 observable 子集：轻量头 '
                          f'{cell(head["external_observable"])}，闭集 LoRA '
                          f'{cell(lora["external_observable"])}。'
                          '与全量测试使用同一批已保存预测，不再次推理或选择 checkpoint。', ''])
    lines.extend(['上述是两种独立训练协议内的比较。机位组测试仍来自高分辨率域，'
                  '不能用其分数替代官方外部域成绩；两组 CI 也不是跨域差异的因果分解。'
                  'LoRA 结论限于本轮实际曝光、固定前缀和45分钟预算。', ''])
    return lines


def cell(metric: dict[str, Any]) -> str:
    if not metric.get('count'):
        return 'N/A (empty)'
    low, high = metric['macro_f1_ci95']
    return f'{metric["macro_f1"] * 100:.2f} [{low * 100:.2f}, {high * 100:.2f}]'


def front(rows: list[dict[str, Any]], quality: str) -> list[str]:
    """Descriptive accuracy/latency nondominance, never an external hyperparameter selector."""
    return [row['name'] for row in rows if not any(
        other['latency_p50_ms'] <= row['latency_p50_ms'] and
        other[quality] >= row[quality] and
        (other['latency_p50_ms'] < row['latency_p50_ms'] or other[quality] > row[quality])
        for other in rows)]


def collect() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    results = read_json(OUTPUT / 'temporal_results.json')
    for protocol in ('official', 'cluster'):
        for family in ('B4', 'B5'):
            name = f'{protocol}__{family}'
            results[name] = read_json(OUTPUT / 'closed_lora' / name / 'metrics.json')
    latency = read_json(OUTPUT / 'latency_results.json')
    rows = []
    for name, row in latency.items():
        metric = results[name]
        summary = row['summary']
        point = {'name': name, 'protocol': row['protocol'], 'kind': row['kind'],
                 'dev_macro_f1': metric['dev']['macro_f1'],
                 'test_macro_f1': metric['test']['macro_f1'],
                 'observable_macro_f1': metric.get('external_observable', {}).get('macro_f1'),
                 'latency_p50_ms': summary['e2e_ms']['p50'],
                 'latency_p95_ms': summary['e2e_ms']['p95'],
                 'vision_p50_ms': summary['vision_ms']['p50'],
                 'backend_p50_ms': summary['backend_ms']['p50'],
                 'visual_tokens_p50': summary['visual_tokens']['p50'],
                 'peak_vram_gib': row['peak_vram_gib'], 'measured_clips': summary['count']}
        assert point['measured_clips'] == 50
        rows.append(point)
    for protocol in ('cluster', 'official'):
        selected = [row for row in rows if row['protocol'] == protocol]
        dev_front = set(front(selected, 'dev_macro_f1'))
        test_front = set(front(selected, 'test_macro_f1'))
        visible_front = set(front(selected, 'observable_macro_f1')) if protocol == 'official' \
            else set()
        for row in selected:
            row['dev_pareto'] = row['name'] in dev_front
            row['test_pareto_descriptive_only'] = row['name'] in test_front
            row['observable_pareto_descriptive_only'] = row['name'] in visible_front
    atomic_json(OUTPUT / 'pareto_points.json', rows)
    with (OUTPUT / 'pareto_points.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return results, rows


def plot(rows: list[dict[str, Any]]) -> None:
    sys.path.insert(0, str(ROOT / 'cache/p02-plot'))
    os.environ['MPLCONFIGDIR'] = str(OUTPUT / 'matplotlib_cache')
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    views = [('cluster', 'test_macro_f1', 'Rig-cluster holdout'),
             ('official', 'test_macro_f1', 'Official external: all 1109'),
             ('official', 'observable_macro_f1', 'Official external: observable')]
    for axis, (protocol, quality, title) in zip(axes, views):
        selected = [row for row in rows if row['protocol'] == protocol]
        for kind, marker, color in [('frozen_head', 'o', '#246b91'),
                                    ('closed_lora', 's', '#b35a20')]:
            subset = [row for row in selected if row['kind'] == kind]
            axis.scatter([row['latency_p50_ms'] for row in subset],
                         [row[quality] * 100 for row in subset],
                         s=35, marker=marker, color=color, alpha=0.8, label=kind)
        efficient = set(front(selected, quality))
        points = sorted([row for row in selected if row['name'] in efficient],
                         key=lambda row: row['latency_p50_ms'])
        axis.plot([row['latency_p50_ms'] for row in points],
                   [row[quality] * 100 for row in points], color='#555555', linewidth=1)
        for row in points:
            short = row['name'].split('__', 1)[1].replace('H1-MLP-Diff', 'MLP')
            short = short.replace('H2-Temporal-1DConv', 'Conv')
            short = short.replace('H3-Tiny-Transformer', 'Trf')
            axis.annotate(short, (row['latency_p50_ms'], row[quality] * 100),
                           xytext=(3, 5), textcoords='offset points', fontsize=7)
        axis.set_xscale('log')
        axis.set_xlabel('End-to-end P50 latency (ms), batch=1')
        axis.set_ylabel('Macro-F1 (%)')
        axis.set_title(title)
        axis.grid(alpha=0.15)
    axes[0].legend(fontsize=8)
    figure.savefig(OUTPUT / 'accuracy_latency_pareto.png', dpi=180)
    figure.savefig(OUTPUT / 'accuracy_latency_pareto.svg')
    plt.close(figure)


def details(lines: list[str], name: str, result: dict[str, Any]) -> None:
    lines.extend([f'## {name} 全量细分指标', ''])
    for role in ('dev', 'test', 'external_observable'):
        if role not in result:
            continue
        metric = result[role]
        lines.extend([f'### {role}', '', f'N={metric["count"]}，Macro-F1 % [95% CI] '
                      f'{cell(metric)}，Balanced Accuracy={metric["balanced_accuracy"] * 100:.2f}%，'
                      f'class_5 预测={metric["prediction_proportions"][5] * 100:.2f}%。', ''])
        if 'rig_cluster_macro_f1_ci95' in metric:
            lines.extend([f'额外机位 Cluster Bootstrap CI：'
                          f'{metric["rig_cluster_macro_f1_ci95"]}，'
                          f'rig cluster 数={metric["rig_clusters"]}。', ''])
        lines.extend(['| 类别 | N | Precision | Recall | F1 |', '|---|---:|---:|---:|---:|'])
        for index in range(6):
            lines.append(f'| class_{index} | {metric["support"][index]} | '
                         f'{metric["precision"][index]:.4f} | {metric["recall"][index]:.4f} | '
                         f'{metric["f1"][index]:.4f} |')
        lines.extend(['', '混淆矩阵：行=真值，列=预测，class_0..class_5。', '', '```text'])
        lines.extend(' '.join(f'{number:5d}' for number in row)
                     for row in metric['confusion_matrix'])
        lines.extend(['```', '', '| 长度桶 | N | F1 % [CI] | 缺失类 |', '|---|---:|---|---|'])
        for bucket, value in metric['length_buckets'].items():
            lines.append(f'| {bucket} | {value["count"]} | {cell(value)} | '
                         f'{value.get("missing_classes", [])} |')
        lines.append('')


def acceptance() -> dict[str, Any]:
    from ix.obs.p02_campaign import gates

    gates()
    boundary = boundaries()
    assert boundary['production'] == read_json(OUTPUT / 'initial_boundary.json')['production']
    assert snapshot_v32() == read_json(OUTPUT / 'v32_preservation.json')
    for relative, digest in read_json(OUTPUT / 'inherited_artifact_checksums.json').items():
        assert sha256(ROOT / relative) == digest
    gpu = gpu_ready()
    locked = OUTPUT / 'temporal_heads/all_groups_locked.json'
    heads = read_json(locked)
    assert len(heads['groups']) == 30 and not heads['external_selection']
    for name in heads['groups']:
        receipt = read_json(OUTPUT / 'temporal_heads' / f'{name}.test_predictions_once.json')
        assert receipt['lock_sha256'] == sha256(locked) and receipt['inference_attempts'] == 1
        assert receipt['created_unix'] >= heads['locked_unix']
    for protocol in ('official', 'cluster'):
        for family in ('B4', 'B5'):
            folder = OUTPUT / 'closed_lora' / f'{protocol}__{family}'
            lock = folder / 'selection_locked.json'
            receipt = read_json(folder / 'test_predictions_once.json')
            assert receipt['selection_sha256'] == sha256(lock)
            assert receipt['inference_attempts'] == 1
            assert receipt['created_unix'] >= read_json(lock)['locked_unix']
            count = 1109 if protocol == 'official' else 871
            assert len(receipt['predictions']) == count
            stage = read_json(OUTPUT / f'{protocol}-{family}.status.json')
            assert stage['status'] == 'completed' and stage['elapsed_seconds'] <= 2700
            selected = read_json(lock)
            model_audit = read_json(folder / 'model_audit.json')
            assert selected['base_parameters_unchanged']
            assert model_audit['trainable_parameters'] == 1490944
            assert model_audit['trainable_dtype'] == 'float32'
            assert not model_audit['vision_trainable']
            for filename, digest in selected['adapter_sha256'].items():
                assert sha256(Path(selected['adapter']) / filename) == digest
    latency = read_json(OUTPUT / 'latency_results.json')
    assert len(latency) == 34
    expected_ids = read_json(OUTPUT / 'latency_sample_plan.json')['sample_ids']
    assert len(set(expected_ids)) == 50
    for row in latency.values():
        assert row['warmup_excluded'] == 3 and row['summary']['count'] == 50
        assert [sample['sample_id'] for sample in row['records']] == expected_ids
        assert row['summary']['vision_ms']['min'] > 0
    result = {'status': 'passed', 'boundary': boundary, 'gpu_after': gpu,
              'production_unchanged': True, 'v32_preserved': True,
              'all_external_and_observable_reported': True, 'p03_started': False,
              'checked_unix': time.time()}
    atomic_json(OUTPUT / 'completion_audit.json', result)
    return result


def report(config: ReportConfig = ReportConfig()) -> None:
    results, points = collect()
    plot(points)
    audit = read_json(OUTPUT / 'observability_audit.json')
    split = read_json(OUTPUT / 'rig_cluster_split.json')
    resolutions = resolution_audit()
    prefix = read_json(OUTPUT / 'closed_prefix_audit.json')
    lines = ['# Enterprise v4 / P0-2：可观测性、严格机位划分与精度–时延实测', '',
             '本轮为两个独立训练协议：A=cluster_train/dev/test，B=官方 train/internal_dev/external。'
             '同一模型族在 A/B 使用不同训练权重；绝不将官方训练过的模型当作 cluster_test 留出结果。'
             '类别始终匿名 class_0..class_5。', '', *outcome_summary(results),
             '## 全量透视可观测性审计', '',
             '在固定有效 FOV、原分辨率 8-bit 灰度 0..255 上计算 16 帧全部 120 对 MAD。'
             '阈值 exact_frozen<0.001、near_frozen<0.05、observable≥0.05；不读取标签分桶。'
             '同时保存归一化值与精确零差计数；16 个采样时刻之外的短暂运动仍可能漏检。', '',
             '| 原划分 | 分组 | N | exact_frozen | 像素精确相同 | near_frozen | observable |',
             '|---|---|---:|---:|---:|---:|---:|']
    for role, groups in audit['summaries'].items():
        for group, row in groups.items():
            counts = row['bucket_counts']
            lines.append(f'| {role} | {group} | {row["count"]} | '
                         f'{counts.get("exact_frozen", 0)} | {row["exactly_zero_count"]} | '
                         f'{counts.get("near_frozen", 0)} | {counts.get("observable", 0)} |')
    lines.extend(['', f'外部全量分母始终 1109，可观测子集分母 '
                  f'{audit["external_observable_count"]}，子集由像素阈值独立选定。'
                  '冻结的非 class_5 标签不等同于医生动作错误；输入录像本身可能未更新，'
                  '闭集分类器不能从不变画面恢复不可见的动作。', '',
                  '原始帧头分辨率审计（描述统计，不用于拟合预处理）：', '',
                  '| 原划分 | 视频分辨率计数 | 片段分辨率计数 |', '|---|---|---|'])
    for role, row in resolutions.items():
        lines.append(f'| {role} | {row["videos"]} | {row["clips"]} |')
    non5 = audit['summaries']['external_test']['class_0_to_4']
    frozen_count = non5['bucket_counts']['exact_frozen']
    lines.extend(['', f'外部非 class_5 共 {non5["count"]} 段，其中 exact_frozen '
                  f'{frozen_count} 段（{frozen_count / non5["count"] * 100:.2f}%），'
                  f'16个采样画面逐像素完全相同 {non5["exactly_zero_count"]} 段。', '',
                  '## 严格机位相似组划分', '',
                  f'图规则：{split["edge_rule"]}；192 个高分辨率视频共 '
                  f'{split["cluster_count"]} 个连通分量。所有相似性边不跨集合。'
                  '这些是冻结视觉/哈希定义的采集机位代理组，不是患者身份标签。', '',
                  '| 集合 | Cluster | 视频 | 片段 | 比例 | 六类计数 |',
                  '|---|---:|---:|---:|---:|---|'])
    for role, row in split['partitions'].items():
        lines.append(f'| {role} | {len(row["clusters"])} | {len(row["videos"])} | '
                     f'{row["count"]} | {row["fraction"]:.4f} | {row["class_counts"]} |')
    lines.extend(['', f'最大跨 Cluster cosine={split["maximum_cross_cluster_cosine"]:.8f}；'
                  f'最大跨集合 cosine={split["maximum_cross_partition_cosine"]:.8f}。'
                  '划分仅按组、样本数及六类覆盖做一次分层选择，未使用任何模型表现。', '',
                  '## 模型与训练控制', '',
                  '冻结头复用 P0-1B 特征，gray4/8/16 与 trgb4/8 都是确定性索引子集，'
                  '没有重跑全量视觉塔或插值特征。所有帧先 L2 归一化。'
                  'H1=TemporalDiffPool+LayerNorm/MLP(128)；H2=差分通道拼接、'
                  '5120→128 投影、Depthwise/Standard Conv、Attention Pool；'
                  'H3=192维两层 Transformer、学习 CLS/位置编码。', '',
                  'H1 标准化拟合 train 的聚合向量，H2/H3 拟合 train 的帧向量；'
                  '训练特征 Dropout=0.1、Gaussian σ=0.02，评测无增强。'
                  '各组 standard/balanced CE × tau={0,0.5,1}，100 epoch 上限、'
                  '15 epoch patience，固定 seed=42、AdamW lr=0.001、weight_decay=0.01。'
                  '30 组全部 dev 锁定后才执行相应测试预测。', '',
                  'LoRA 使用冻结 BF16 Qwen3.5-4B + FP32 rank4/alpha8 语言侧适配器，'
                  'microbatch=1、累积8、重入梯度检查点；仅更新1490944个 LoRA 参数。'
                  '固定前缀末端 hidden 与冻结词表中 0..5 六行相乘，FP32 闭集 CE，'
                  '不生成自由文本、不训练格式 token。单样本损失先乘类别权重再累积，'
                  '避免默认 weighted CE 在 microbatch=1 时抵消权重。', '',
                  '闭集位置沿用此轮固定 chat 模板，末尾为 assistant 后的 `<think>\\n`；'
                  '不生成思考文本，直接在该固定状态监督六类读出。四组训练与测试位置一致。'
                  '它不是非思考模式下的自由回答，也不是解释能力实验。'
                  '闭集只保证输出候选合法，不保证消除类别先验偏置。'
                  f'模板 SHA256：`{prefix["template_sha256"]}`。', '',
                  '每组 GPU 容器硬超时45分钟；训练循环采用30分钟软预算，'
                  '末轮开发集校验与完整 test 使用预留时间。表中选模秒数包含末轮校验，'
                  '可超过30分钟。报告真实曝光数，不将预算停止称为完整收敛。'
                  '训练以50%概率应用同片段共享的方形裁剪/填充、512缩放、亮度/对比度/噪声。'
                  '所有帧共用几何和噪声，不制造假时序闪烁；dev/test 无增强。', '',
                  '| LoRA 协议/族 | 选择更新/总更新 | 选择时独立样本/训练总数 | 总曝光 | '
                  '增强样本 | dev tau | 选模秒数 | 训练峰值 GiB |',
                  '|---|---|---|---:|---:|---:|---:|---:|'])
    for name, result in results.items():
        if '__B' not in name:
            continue
        row = result['selection']
        lines.append(f'| {name} | {row["updates"]}/{row["updates_total"]} | '
                     f'{row["selected_unique_source_samples_seen"]}/{row["train_samples_total"]} | '
                     f'{row["samples_seen_total"]} | {row["augmented_samples"]} | {row["tau"]} | '
                     f'{row["active_selection_seconds"]:.1f} | '
                     f'{row["peak_gpu_bytes"] / 2**30:.2f} |')
    lines.extend(['', '## 全网格四口径对照：Macro-F1 % [video-cluster 95% CI]', '',
                  '| 模型族 | cluster_dev (A) | cluster_test (A) | internal_dev (B) | '
                  'external all1109 (B) | external observable (B) |',
                  '|---|---|---|---|---|---|'])
    families = [f'{budget}__{head}' for budget in BUDGETS for head in HEADS] + ['B4', 'B5']
    for family in families:
        a = results[f'cluster__{family}']
        b = results[f'official__{family}']
        lines.append(f'| {family} | {cell(a["dev"])} | {cell(a["test"])} | '
                     f'{cell(b["dev"])} | {cell(b["test"])} | '
                     f'{cell(b["external_observable"])} |')
    lines.extend(['', '主 CI 使用1000次 video_id 聚类 Bootstrap；A 另外附机位 Cluster CI。'
                  '以下各项有完整每类 Recall、混淆矩阵及长度分层。', '',
                  '## 正式实测 Accuracy–Latency–VRAM 表', '',
                  '34 个真实权重工作点，各3次 warmup 后50段，batch=1；'
                  '样本来自固定训练片段列表，不按标签或结果选择。E2E 包含 JPEG 解码、'
                  '固定 FOV 裁剪/时序图构造、processor、设备搬运与最终类别评分，'
                  '排除一次性模型加载/FOV发现；CUDA 同步，组件用 CUDA Events。'
                  '视觉耗时只累计各次视觉 forward，CPU池化/分批间搬运另计入E2E。'
                  '视觉编码重新运行，无 npy 特征命中，也不做像素去重。'
                  'P2 只测闭集 prefill，不包含多 token 解释生成。', '',
                  '| 工作点 | test F1 % | token P50 | 视觉 P50 ms | backend P50 ms | '
                  'E2E P50/P95 ms | 峰值 GiB | dev前沿 | 终局前沿(描述) |',
                  '|---|---:|---:|---:|---:|---|---:|---|---|'])
    for row in points:
        lines.append(f'| {row["name"]} | {row["test_macro_f1"] * 100:.2f} | '
                     f'{row["visual_tokens_p50"]:.0f} | {row["vision_p50_ms"]:.2f} | '
                     f'{row["backend_p50_ms"]:.2f} | {row["latency_p50_ms"]:.2f}/'
                     f'{row["latency_p95_ms"]:.2f} | {row["peak_vram_gib"]:.2f} | '
                     f'{row["dev_pareto"]} | {row["test_pareto_descriptive_only"]} |')
    lines.extend(['', '前沿以延迟越低、F1越高定义，VRAM单独作为资源约束。'
                  '外部前沿仅为锁定后的描述统计，不按外部成绩回选权重、tau或训练增强。'
                  '不同数据口径各自成图，不能横向混用分母。', '',
                  '![Accuracy-latency Pareto](../outputs/v4_p02/accuracy_latency_pareto.png)', '',
                  '## 工程选型结论', '',
                  '1. 先执行轻量像素可观测性检查；冻结/近冻结输入记录为输入证据不足，'
                  '请求更新连续影像或扩大观察区间，不能用多数类预测替代可靠动作观察。',
                  '2. 快速初筛候选从 cluster_dev 的精度–时延前沿选择，'
                  '可作为 locate_motion_candidates 的片段打分组件；'
                  '连续时间定位还需滑窗级验证。保持完整背景参照，'
                  '不把像素方向直接命名为体内推进/回撤。',
                  '3. 闭集 LoRA 是否作为候选复核器由同预算训练、dev前沿及资源开销决定；'
                  '详细讲解仍是另一项带事实约束的 VLM 任务，闭集分数不等于医学解释。',
                  '4. 8765 当前基线不切换。本轮只交付对照证据与候选，'
                  '不使用 external_observable 的局部改善替代全量1109结果。', '',
                  '### 按 dev 预先选择的每预算候选', ''])
    chosen = read_json(OUTPUT / 'temporal_heads/all_groups_locked.json')['dev_winners_by_budget']
    for key, name in chosen.items():
        lines.append(f'- {key}: {name}')
    policy = read_json(OUTPUT / 'deployment_selection_plan.json')
    fast = choose_fast_tier(points, policy['dev_gap'])
    closed = max([row for row in points if row['protocol'] == 'cluster' and
                  row['kind'] == 'closed_lora'], key=lambda row: row['dev_macro_f1'])
    admit = (closed['dev_macro_f1'] - fast['dev_macro_f1'] >= policy['dev_gap'] and
             closed['latency_p95_ms'] <= policy['closed_p95_sla_ms'] and
             closed['peak_vram_gib'] <= policy['max_vram_gib'])
    proposal = {'selection_uses_external': False, 'policy': policy, 'fast_tier': fast,
                 'closed_tier': closed, 'closed_tier_meets_dev_gain_and_resource_rule': admit,
                 'production_switched': False}
    atomic_json(OUTPUT / 'production_candidates.json', proposal)
    lines.extend(['', '### 固定 dev/资源规则给出的具体候选', '',
                  f'规则在 LoRA 完成及延迟测量前冻结：快速层从 cluster_dev 最佳分数下降不超过 '
                  f'{policy["dev_gap"] * 100:.0f}pp 的冻结头中取最低 P50。', '',
                  f'快速初筛候选：`{fast["name"]}`，dev F1 '
                  f'{fast["dev_macro_f1"] * 100:.2f}%，E2E P50/P95 '
                  f'{fast["latency_p50_ms"]:.2f}/{fast["latency_p95_ms"]:.2f}ms，'
                  f'峰值 {fast["peak_vram_gib"]:.2f}GiB。', '',
                  f'闭集复核候选：`{closed["name"]}`，相对快速层 dev 增益 '
                  f'{(closed["dev_macro_f1"] - fast["dev_macro_f1"]) * 100:+.2f}pp；'
                  f'通过预设增益/时延/显存规则：{admit}。'
                  '若为 False，闭集分类不增加这一层，解释型 VLM 仍按问答需求介入。', ''])
    for name, result in results.items():
        details(lines, name, result)
    done = acceptance()
    lines.extend(['## 最终验收', '', f'{done}', '',
                  '全部模型和报表均在 UUID 校验 HDD。GPU 已释放，'
                  '8765 HTTP200，原 PID 保持不变，SSD>15GiB。停止于P0-2，不启动P0-3。', ''])
    (ROOT / 'reports' / config.name).write_text('\n'.join(lines))
    print('P0-2 report completed', ROOT / 'reports' / config.name, flush=True)


if __name__ == '__main__':
    report()
