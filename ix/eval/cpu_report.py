"""Render P0-1A from immutable CPU results, with anonymous class evidence only."""
from __future__ import annotations

from ix.obs.cpu_runtime import OUTPUT
from ix.obs.runtime import ROOT, read_json, sha256


def f1_cell(metrics: dict) -> str:
    low, high = metrics['macro_f1_ci95']
    return f'{metrics["macro_f1"]*100:.2f} [{low*100:.2f}, {high*100:.2f}]'


def render() -> None:
    results = read_json(OUTPUT / 'baseline_results.json')['results']
    profile = read_json(OUTPUT / 'class_motion_profile.json')
    candidates = read_json(ROOT / 'reports/v4_p01a_dedup_candidates.json')
    split = read_json(OUTPUT / 'cathaction_p01a_split.json')
    lock = read_json(OUTPUT / 'baselines/all_methods_locked.json')
    lines = ['# Enterprise v4 / P0-1A 纯 CPU 验收报告', '',
             '本轮只执行固定规则图像处理、光流、CPU Logistic Regression 和静态 AST 审计。'
             '没有导入大模型模块、没有 GPU 访问、没有人工复核或类别语义命名。', '',
             '## 数据协议与边界', '',
             f'5,176 段 / 477 视频；原始划分保持 {split["counts"]}，video_id 两两零交集。'
             '23 条异常继续隔离。pHash 候选没有触发任何分组移动或删除。', '',
             f'划分 SHA256：`{sha256(OUTPUT / "cathaction_p01a_split.json")}`。', '',
             '源 CSV 和全部有效区间文件清单核验通过。采样输入执行完整图片解码。'
             '外部集只应用预先固定的、仅依赖自身像素的裁剪和特征规则，没有参与全局统计拟合。'
             '标准化仅拟合 train，C 与类别权重只由 internal_dev Macro-F1 选择。', '',
             '旧项目已经评估过同一官方 validation，因此本轮属于前瞻锁定评测，'
             '不是新采集且历史上从未访问过的测试队列。本轮没有读取旧阶段成绩进行选参。', '',
             '## 去黑边哈希候选初筛', '',
             '每视频均匀抽取 5 帧，以固定像素规则定位一次 FOV，随后四边各内缩 5%。'
             '所有哈希均在该有效矩形计算，不在未裁剪原图上计算。'
             '对齐五个采样位置，分别取 pHash/dHash 汉明距离中位数；联合阈值要求两者均通过。', '',
             '| 联合距离阈值 | 候选对 | train/internal 跨集候选 | 官方 train/external 候选 | '
             '候选聚类数 |', '|---|---:|---:|---:|---:|']
    for threshold, band in candidates['threshold_bands'].items():
        lines.append(f'| ≤{threshold} | {band["joint_pairs"]} | '
                     f'{band["cross_internal_pairs"]} | {band["cross_official_pairs"]} | '
                     f'{len(band["phash_candidate_clusters"])} |')
    lines.extend(['', '以上只是 phash_candidate_clusters，待 P0-1B 冻结视觉嵌入余弦二次复核。'
                  '同机位或同仿体可能相似，不能直接认定为同一病例。'
                  '5% 内缩降低边缘影响，不保证完全消除圆形准直黑角；报告保留剩余暗像素比例及'
                  '裁剪回退状态。仅五帧对齐也可能漏掉时间偏移的副本。', '',
                  '## 仅 train 全量匿名统计画像', '',
                  '| 类别 | 样本数 | 占比 | 帧长 min/P10/P50/P90/max | <16 帧占比 |',
                  '|---|---:|---:|---|---:|'])
    for label, row in profile['classes'].items():
        length = row['length_frames']
        values = '/'.join(f'{length[key]:.1f}' for key in ('min', 'p10', 'p50', 'p90', 'max'))
        lines.append(f'| {label} | {row["count"]} | {row["fraction"]:.3f} | {values} | '
                     f'{row["under16_fraction"]:.3f} |')
    lines.extend(['', '| 类别 | 全量片段数 | 补偿残差能量 P50 | 光流像素 P50 的中位数 | '
                  '光流像素 P90 的中位数 | 响应区长宽比 P50 |', '|---|---:|---:|---:|---:|---:|'])
    for label, row in profile['classes'].items():
        lines.append(f'| {label} | {row["physical_clip_count"]} | '
                     f'{row["residual_energy"]["p50"]:.6f} | '
                     f'{row["flow_pair_pixel_p50"]["p50"]:.6f} | '
                     f'{row["flow_pair_pixel_p90"]["p50"]:.6f} | '
                     f'{row["high_response_component_aspect_ratio"]["p50"]:.3f} |')
    lines.extend(['', '统计口径：每段均匀 16 帧，固定内缩 FOV 后统一 192×192；'
                  '先全局平移补偿，再计算 15 对帧的残差和 Farneback 光流。'
                  'P50/P90 先在单帧对像素上计算，再汇总各帧对的分布，'
                  '并非将所有光流像素合并后的分位数。FPS 未核实，单位为每采样帧对的像素。', '',
                  '### 主运动方向分布', '',
                  '图像坐标八个方向桶；低响应对记为未知，不给匿名类解释医学含义。', '',
                  '| 类别 | 八桶方向概率 | 低响应帧对数 |', '|---|---|---:|'])
    for label, row in profile['classes'].items():
        values = [round(value, 4) for value in row['dominant_direction_probability_8bins']]
        lines.append(f'| {label} | {values} | {row["direction_below_noise_pairs"]} |')
    lines.extend(['', '### 标注相邻转移矩阵', '',
                  '同视频按开始帧排序的相邻标注，允许中间存在间隙；行是前类、列是后类。', '',
                  '```text', *[' '.join(f'{value:.4f}' for value in row)
                              for row in profile['transition_probabilities']], '```', '',
                  '## 五组 CPU 基线：完整对照', '',
                  'B0-b1 为原始帧长和 log1p 帧长；B0-b2 再加相对起止位置；'
                  'B1-pure 为 46 维纯像素/运动特征；B1+meta 为 46+4 维。'
                  '四组可学习方法统一使用 Logistic Regression，预先固定 C={0.01,0.1,1,10}，'
                  '对比 standard/balanced 权重。相同开发分数按预设遍历顺序保留先到者。', '',
                  f'五组方法于 Unix {lock["locked_unix"]} 全部锁定后才生成外部预测。'
                  '各方法的唯一外部预测独立落盘，重建报告/置信区间不会再推理。', '',
                  '| 方法 | 维度 | 开发选参 C/权重 | 内部 Macro-F1 % [95% CI] | '
                  '外部 Macro-F1 % [95% CI] | 外部 Acc % | 外部 Balanced Acc % |',
                  '|---|---:|---|---:|---:|---:|---:|'])
    for method, result in results.items():
        selected = lock['methods'][method]
        setting = (f'{selected["C"]}/{selected["class_weight"]}' if method != 'B0-a'
                   else 'constant class_5')
        metric = result['external_test']
        lines.append(f'| {method} | {selected.get("dimension", 0)} | {setting} | '
                     f'{f1_cell(result["internal_dev"])} | {f1_cell(metric)} | '
                     f'{100*metric["accuracy"]:.2f} | {100*metric["balanced_accuracy"]:.2f} |')
    for method, result in results.items():
        lines.extend(['', f'## {method} 细分指标', ''])
        for role in ('internal_dev', 'external_test'):
            metric = result[role]
            lines.extend([f'### {role}', '', '| 类别 | Precision | Recall | F1 | 预测比例 |',
                          '|---|---:|---:|---:|---:|'])
            for label in range(6):
                lines.append(f'| class_{label} | {metric["precision"][label]:.4f} | '
                             f'{metric["recall"][label]:.4f} | {metric["f1"][label]:.4f} | '
                             f'{metric["prediction_proportions"][label]:.4f} |')
            lines.extend(['', '混淆矩阵：行=真值，列=预测，均按 class_0..class_5。', '',
                          '```text', *[' '.join(f'{value:5d}' for value in row)
                                      for row in metric['confusion_matrix']], '```', '',
                          '| 长度桶 | N | Macro-F1 % [95% CI] | 缺失类别 |', '|---|---:|---:|---|'])
            for bucket, row in metric['length_buckets'].items():
                if row['count']:
                    lines.append(f'| {bucket} | {row["count"]} | {f1_cell(row)} | '
                                 f'{row["missing_classes"]} |')
                else:
                    lines.append(f'| {bucket} | 0 | N/A | 全部 |')
    b0 = results['B0-b1']['external_test']['macro_f1']
    b2 = results['B0-b2']['external_test']['macro_f1']
    pure = results['B1-pure']['external_test']['macro_f1']
    combined = results['B1+meta']['external_test']['macro_f1']
    lines.extend(['', '## 实测解释与后续边界', '',
                  f'增加相对位置的外部 F1 增量为 {100*(b2-b0):+.2f} 个百分点；'
                  f'已有完整元数据后再加入物理特征的增量为 {100*(combined-b2):+.2f} 个百分点。'
                  f'纯物理特征外部 F1 为 {100*pure:.2f}%。这些是固定基准上的观察差异，'
                  '不用于重新选择本轮超参。', '',
                  'Macro-F1 固定包含六类，缺类按零计，因此仅包含一个类的长度桶即使全部答对，'
                  '六类 Macro-F1 上限仍为 16.67%，应结合缺类标记、样本数和混淆矩阵理解。'
                  'CI 为 1,000 次 video_id 聚类百分位 Bootstrap，不代表多随机种子训练方差。', '',
                  'B1 没有显式帧长/位置，但均匀抽帧的帧间距仍随片段长度变化，'
                  '重复短片段也会带来隐含长度相关性。光流不等于器械分割或临床动作真值。', '',
                  '所有标准化器均只拟合 train；全部类别名称保持匿名。'
                  '完整选参、预测、缓存 SHA 和训练统计在 outputs/v4_p01a/。'
                  '本轮停止，不自动启动 P0-1B、视觉嵌入、SFT/LoRA 或其他 GPU 队列。'])
    (ROOT / 'reports/v4_p01a_cpu_baselines.md').write_text('\n'.join(lines) + '\n')
