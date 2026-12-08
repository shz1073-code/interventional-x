"""CPU plotting in the existing conda environment; no package installation."""
from __future__ import annotations

from typing import Any

from ix.obs.runtime import ROOT, read_json

OUT = ROOT / 'outputs/v4_p1b'


def plot_timeline(targets: list[dict[str, Any]], predictions: dict[str, list[dict[str, Any]]],
                  videos: list[str]) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 1, figsize=(13, 8), constrained_layout=True)
    palette = plt.get_cmap('tab10')
    for axis, video in zip(axes, videos[:4]):
        for level, (name, rows) in enumerate([('GT', targets),
                ('Flow (class-agnostic)', predictions['flow']),
                ('TRGB smoothed', predictions['smooth'])]):
            seen = set()
            for row in rows:
                key = (row['start'], row['stop'])
                if row['video_id'] != video or (name.startswith('Flow') and key in seen):
                    continue
                seen.add(key)
                axis.broken_barh([(row['start'], row['stop'] - row['start'] + 1)],
                                  (level - 0.3, 0.6), facecolors=palette(row['label']))
        axis.set_yticks([0, 1, 2], ['GT', 'Flow', 'Smoothed'])
        axis.set_title(video)
        axis.set_xlabel('Absolute source frame (inclusive intervals)')
    figure.savefig(OUT / 'timeline_examples.png', dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    value = read_json(OUT / 'timeline_input.json')
    plot_timeline(value['targets'], value['predictions'], value['videos'])
