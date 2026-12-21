"""Đo chu kỳ dáng đi và vẽ phase portrait của khớp cổ chân từ các CSV của bước V3.

Dùng để đối chiếu định lượng với Fig. 4 của bài báo Humanoid-Gym (arXiv:2404.05695).
Lưu ý: cột `knee_q` / `knee_dq` trong CSV lấy chỉ số khớp 4 của XBot-L,
chỉ số này là `left_ankle_pitch_joint` (khớp gối là chỉ số 3), nên đây là khớp CỔ CHÂN.

Cách chạy (từ thư mục gốc của gói nộp):
    python scripts/phase_period.py --csv_dir "Kết quả nghiệm thu/V3/csv" \
        --out_png "Kết quả nghiệm thu/V3/phase_portrait_V3.png"
"""
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RUNS = {
    'Isaac Gym (phẳng)': 'v3_isaac_flat_policy_example_*.csv',
    'MuJoCo (phẳng)': 'v3_mujoco_flat_policy_example_*.csv',
    'MuJoCo (gồ ghề)': 'v3_mujoco_terrain_policy_example_*.csv',
}
T0, T1 = 1.0, 6.0  # cửa sổ 5 giây sau giai đoạn khởi động


def load(csv_dir, pattern):
    path = sorted(glob.glob(os.path.join(csv_dir, pattern)))[0]
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r['time_step']) for r in rows])
    q = np.array([float(r['knee_q']) for r in rows])
    dq = np.array([float(r['knee_dq']) for r in rows])
    return t, q, dq


def gait_period(t, q):
    """Chu kỳ = khoảng cách trung bình giữa các lần q cắt lên qua giá trị trung bình."""
    x = q - q.mean()
    idx = np.where(np.diff(np.sign(x)) > 0)[0]
    return float(np.diff(t[idx]).mean()) if len(idx) > 2 else float('nan')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv_dir', required=True)
    ap.add_argument('--out_png', required=True)
    a = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    print('Cấu hình | q min..max (rad) | dq min..max (rad/s) | chu kỳ (s)')
    for ax, (name, pattern) in zip(axes, RUNS.items()):
        t, q, dq = load(a.csv_dir, pattern)
        m = (t >= T0) & (t <= T1)
        ax.plot(q[m], dq[m], lw=0.8)
        ax.set_title(name)
        ax.set_xlabel('q (rad)')
        ax.grid(alpha=0.3)
        print(f'{name} | {q[m].min():.3f}..{q[m].max():.3f} | {dq[m].min():.2f}..{dq[m].max():.2f} | {gait_period(t[m], q[m]):.3f}')
    axes[0].set_ylabel('dq (rad/s)')
    fig.suptitle('Phase portrait khớp cổ chân trái (chỉ số 4), cửa sổ 1–6 s, vx = 0,4 m/s')
    fig.tight_layout()
    fig.savefig(a.out_png, dpi=130)
