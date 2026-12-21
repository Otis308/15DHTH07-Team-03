import isaacgym
import os, sys, time, math, argparse
from collections import deque
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch, mujoco

sys.path.append('/kaggle/working/humanoid-gym')
from humanoid.envs import XBotLCfg
from humanoid.scripts.sim2sim import get_obs, quaternion_to_euler_array, pd_control, cmd


class Sim2simCfg(XBotLCfg):
    class sim_config:
        mujoco_model_path = '/kaggle/working/humanoid-gym/resources/robots/XBot/mjcf/XBot-L.xml'
        sim_duration, dt, decimation = 8.0, 0.001, 10

    class robot_config:
        kps = np.array([200, 200, 350, 350, 15, 15] * 2, dtype=np.double)
        kds = np.array([10] * 12, dtype=np.double)
        tau_limit = 200.0 * np.ones(12, dtype=np.double)


def run_one(policy, cfg, mass_scale=1.0, friction_scale=1.0, delay_steps=0):
    model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
    model.body_mass[:] *= mass_scale
    model.body_inertia[:] *= mass_scale
    model.geom_friction[:, 0] *= friction_scale
    model.opt.timestep = cfg.sim_config.dt
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    fall_z, na = data.qpos[2] - 0.25, cfg.env.num_actions
    target_q, action = np.zeros(na), np.zeros(na)
    hist_obs = deque([np.zeros([1, cfg.env.num_single_obs], dtype=np.float32)] * cfg.env.frame_stack, maxlen=cfg.env.frame_stack)
    delay_buf = deque([np.zeros(na)] * max(1, delay_steps + 1), maxlen=max(1, delay_steps + 1))

    errors = []
    for step in range(int(cfg.sim_config.sim_duration / cfg.sim_config.dt)):
        q, dq, quat, v, omega, _ = get_obs(data)
        if step % cfg.sim_config.decimation == 0:
            obs = np.zeros([1, cfg.env.num_single_obs], dtype=np.float32)
            eu = quaternion_to_euler_array(quat)
            eu[eu > math.pi] -= 2 * math.pi
            t = step * cfg.sim_config.dt
            obs[0, 0], obs[0, 1] = math.sin(2 * math.pi * t / 0.64), math.cos(2 * math.pi * t / 0.64)
            obs[0, 2:5] = [cmd.vx * cfg.normalization.obs_scales.lin_vel, cmd.vy * cfg.normalization.obs_scales.lin_vel, cmd.dyaw * cfg.normalization.obs_scales.ang_vel]
            obs[0, 5:17], obs[0, 17:29] = q[-na:] * cfg.normalization.obs_scales.dof_pos, dq[-na:] * cfg.normalization.obs_scales.dof_vel
            obs[0, 29:41], obs[0, 41:44], obs[0, 44:47] = action, omega, eu
            hist_obs.append(np.clip(obs, -cfg.normalization.clip_observations, cfg.normalization.clip_observations))

            pin = np.concatenate(list(hist_obs), axis=1).astype(np.float32)
            with torch.no_grad():
                raw = policy(torch.from_numpy(pin))[0].numpy()
            action = np.clip(raw, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)
            delay_buf.append(action)
            target_q = delay_buf[0] * cfg.control.action_scale
            if t > 1.0:
                errors.append(abs(cmd.vx - v[0]))

        tau = pd_control(target_q, q[-na:], cfg.robot_config.kps, np.zeros(na), dq[-na:], cfg.robot_config.kds)
        data.ctrl = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit)
        mujoco.mj_step(model, data)
        if data.qpos[2] < fall_z:
            return {'trang_thai': 'Nga', 'sai_so_vx': np.nan, 'thoi_gian_song_s': round((step + 1) * cfg.sim_config.dt, 2)}

    return {'trang_thai': 'Thanh cong', 'sai_so_vx': round(float(np.mean(errors)), 4), 'thoi_gian_song_s': 8.0}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--load_model', required=True)
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--out_plot', required=True)
    a = ap.parse_args()
    os.makedirs(a.out_csv, exist_ok=True)
    os.makedirs(a.out_plot, exist_ok=True)

    policy = torch.jit.load(a.load_model, map_location='cpu')
    policy.eval()
    cfg = Sim2simCfg()

    groups = [
        ('khoi_luong', 'mass_scale', [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5], lambda s: round((s - 1) * 100), '%'),
        ('ma_sat', 'friction_scale', [0.2, 0.3, 0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5], lambda s: round((s - 1) * 100), '%'),
        ('tre_dieu_khien', 'delay_steps', [0, 1, 2, 3, 4, 5, 6], lambda s: s, ' buoc'),
    ]
    rows = []
    for name, kw, values, to_x, unit in groups:
        for s in values:
            x = to_x(s)
            label = f'{x:+d}%' if unit == '%' else f'{x}{unit}'
            rows.append({'nhom_nhieu': name, 'muc_nhieu': label, 'gia_tri_x': x, **run_one(policy, cfg, **{kw: s})})

    df = pd.DataFrame(rows)
    ts = time.strftime('%Y%m%d_%H%M%S')
    df.to_csv(f'{a.out_csv}/v5_sim2sim_sweep_{ts}.csv', index=False)
    print(df.to_markdown(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    titles = {'khoi_luong': 'Khối lượng (% thay đổi)', 'ma_sat': 'Hệ số ma sát (% thay đổi)', 'tre_dieu_khien': 'Độ trễ điều khiển (bước, 10ms)'}
    for ax, (key, title) in zip(axes, titles.items()):
        sub = df[df.nhom_nhieu == key].sort_values('gia_tri_x')
        ax.plot(sub['gia_tri_x'], sub['sai_so_vx'], 'o-')
        top = 0.1 if sub['sai_so_vx'].isna().all() else sub['sai_so_vx'].max() * 1.15
        for _, r in sub[sub.trang_thai == 'Nga'].iterrows():
            ax.axvline(r['gia_tri_x'], color='red', linestyle='--', alpha=0.5)
            ax.text(r['gia_tri_x'], top, 'NGÃ', color='red', ha='center', fontsize=9, fontweight='bold')
        ax.set_title(title); ax.set_xlabel('Mức nhiễu'); ax.set_ylabel('Sai số vx (m/s)'); ax.grid(alpha=0.3)
    fig.suptitle('V5 - Mức tụt hiệu năng theo mức nhiễu (MuJoCo)')
    fig.tight_layout()
    fig.savefig(f'{a.out_plot}/v5_sim2sim_sweep_{ts}.png', dpi=150)
