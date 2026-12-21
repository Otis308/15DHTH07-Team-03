import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_seed(seed, v4_dir):
    csvs = sorted(Path(v4_dir).rglob('so_lieu_hoc.csv'), key=lambda p: p.stat().st_mtime)
    matches = [p for p in csvs if f'seed_{seed}' in str(p).lower()]
    path = matches[-1] if matches else (csvs[seed - 1] if len(csvs) >= seed else None)
    if not path:
        return None
    return pd.read_csv(path).pivot(index='iteration', columns='tag', values='value').rename(columns={
        'Train/mean_reward': 'reward', 'Train/mean_episode_length': 'episode_length', 'Loss/value_function': 'value_loss'
    })


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--v4_dir', required=True)
    ap.add_argument('--out_plots', required=True)
    ap.add_argument('--out_csv', required=True)
    a = ap.parse_args()
    Path(a.out_plots).mkdir(parents=True, exist_ok=True)
    Path(a.out_csv).mkdir(parents=True, exist_ok=True)

    data = {f'seed{s}': df for s in (1, 2, 3) if (df := load_seed(s, a.v4_dir)) is not None}
    assert data, 'Không có dữ liệu huấn luyện để vẽ.'
    for name, df in data.items():
        df.to_csv(Path(a.out_csv) / f'v4_{name}_scalars.csv')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, title) in zip(axes, [('reward', 'Mean reward'), ('episode_length', 'Mean episode length'), ('value_loss', 'Value function loss')]):
        for name, df in data.items():
            if col in df:
                ax.plot(df.index, df[col], label=name, linewidth=1.8)
        ax.set_title(title); ax.set_xlabel('Iteration'); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(Path(a.out_plots) / 'v4_training_curves.png', dpi=150); plt.close(fig)

    if all('reward' in d for d in data.values()):
        n = min(len(d) for d in data.values())
        mat = np.stack([d['reward'].values[:n] for d in data.values()])
        x = list(data.values())[0].index[:n]
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.plot(x, mat.mean(0), label='Trung bình 3 seed')
        ax2.fill_between(x, mat.mean(0) - mat.std(0), mat.mean(0) + mat.std(0), alpha=0.25)
        ax2.set_title('Reward trung bình +/- độ lệch chuẩn giữa 3 seed'); ax2.set_xlabel('Iteration'); ax2.grid(alpha=0.3); ax2.legend()
        fig2.tight_layout(); fig2.savefig(Path(a.out_plots) / 'v4_reward_mean_std.png', dpi=150); plt.close(fig2)
