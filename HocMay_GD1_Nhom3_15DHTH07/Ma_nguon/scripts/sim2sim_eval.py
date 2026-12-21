import isaacgym
import os, sys, math, time, argparse
from collections import deque
import numpy as np
import pandas as pd
import torch, mujoco, mujoco_viewer, imageio
from tqdm import tqdm

sys.path.append('/kaggle/working/humanoid-gym')
from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.envs import XBotLCfg
from humanoid.scripts.sim2sim import get_obs, quaternion_to_euler_array, pd_control, cmd

W, H = 1280, 720


def build_cfg(terrain):
    xml = 'XBot-L-terrain.xml' if terrain else 'XBot-L.xml'
    path = f'{LEGGED_GYM_ROOT_DIR}/resources/robots/XBot/mjcf/{xml}'
    if not os.path.exists(path):
        raise FileNotFoundError(f'Không tìm thấy {path}')

    class Sim2simCfg(XBotLCfg):
        class sim_config:
            mujoco_model_path, sim_duration, dt, decimation = path, 8.0, 0.001, 10

        class robot_config:
            kps = np.array([200, 200, 350, 350, 15, 15] * 2, dtype=np.double)
            kds = np.array([10] * 12, dtype=np.double)
            tau_limit = 200.0 * np.ones(12, dtype=np.double)

    return Sim2simCfg()


def run(policy, cfg, args):
    cond = 'terrain' if args.terrain else 'flat'
    model = mujoco.MjModel.from_xml_path(cfg.sim_config.mujoco_model_path)
    model.opt.timestep = cfg.sim_config.dt
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)

    viewer = mujoco_viewer.MujocoViewer(model, data, 'offscreen', width=W, height=H)
    viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = args.cam_distance, args.cam_elevation, args.cam_azimuth

    os.makedirs(args.out_video, exist_ok=True)
    os.makedirs(args.out_csv, exist_ok=True)
    ts = time.strftime('%Y%m%d_%H%M%S')
    prefix = f'v3_mujoco_{cond}_{args.label}'
    vid_path = f'{args.out_video}/{prefix}_video_{ts}.mp4'
    csv_path = f'{args.out_csv}/{prefix}_metrics_{ts}.csv'

    dec = cfg.sim_config.decimation
    writer = imageio.get_writer(vid_path, fps=max(1, int(round(1.0 / (cfg.sim_config.dt * dec)))), macro_block_size=1)

    na = cfg.env.num_actions
    target_q, action = np.zeros(na, dtype=np.double), np.zeros(na, dtype=np.double)
    hist_obs = deque([np.zeros([1, cfg.env.num_single_obs], dtype=np.float32)] * cfg.env.frame_stack, maxlen=cfg.env.frame_stack)
    initial_z, fell_at, n_frames, metrics = float(data.qpos[2]), None, 0, []

    for step in tqdm(range(int(cfg.sim_config.sim_duration / cfg.sim_config.dt)), desc=f'MuJoCo-{cond}'):
        q, dq, quat, v, omega, _ = get_obs(data)
        q_act, dq_act = q[-na:], dq[-na:]

        if step % dec == 0:
            obs = np.zeros([1, cfg.env.num_single_obs], dtype=np.float32)
            eu = quaternion_to_euler_array(quat)
            eu[eu > math.pi] -= 2 * math.pi
            t = step * cfg.sim_config.dt
            obs[0, 0], obs[0, 1] = math.sin(2 * math.pi * t / 0.64), math.cos(2 * math.pi * t / 0.64)
            obs[0, 2:5] = [cmd.vx * cfg.normalization.obs_scales.lin_vel, cmd.vy * cfg.normalization.obs_scales.lin_vel, cmd.dyaw * cfg.normalization.obs_scales.ang_vel]
            obs[0, 5:17] = q_act * cfg.normalization.obs_scales.dof_pos
            obs[0, 17:29] = dq_act * cfg.normalization.obs_scales.dof_vel
            obs[0, 29:41], obs[0, 41:44], obs[0, 44:47] = action, omega, eu
            hist_obs.append(np.clip(obs, -cfg.normalization.clip_observations, cfg.normalization.clip_observations))

            pin = np.concatenate(list(hist_obs), axis=1).astype(np.float32)
            with torch.no_grad():
                action[:] = policy(torch.from_numpy(pin))[0].numpy()
            action = np.clip(action, -cfg.normalization.clip_actions, cfg.normalization.clip_actions)
            target_q = action * cfg.control.action_scale

            metrics.append({
                'time_step': round(t, 4), 'target_vx': cmd.vx, 'actual_vx': round(float(v[0]), 4),
                'base_x': round(float(data.qpos[0]), 4), 'base_y': round(float(data.qpos[1]), 4), 'base_z': round(float(data.qpos[2]), 4),
                'knee_q': round(float(q_act[4]), 4), 'knee_dq': round(float(dq_act[4]), 4),
            })

        tau = pd_control(target_q, q_act, cfg.robot_config.kps, np.zeros(na), dq_act, cfg.robot_config.kds)
        data.ctrl = np.clip(tau, -cfg.robot_config.tau_limit, cfg.robot_config.tau_limit)
        mujoco.mj_step(model, data)

        if fell_at is None and data.qpos[2] < initial_z - 0.25:
            fell_at = round(step * cfg.sim_config.dt, 3)

        viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], data.qpos[2] * 0.6]
        if step % dec == 0:
            writer.append_data(viewer.read_pixels())
            n_frames += 1

    writer.close()
    viewer.close()

    df = pd.DataFrame(metrics)
    df.to_csv(csv_path, index=False)
    err = (df['actual_vx'] - df['target_vx']).abs()
    print(f'[{cond.upper()} - {args.label}] Frames: {n_frames} | MAE(8s): {err.mean():.4f} | MAE(>1s): {err[df["time_step"] > 1.0].mean():.4f} | Ngã: {fell_at or "KHÔNG"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--load_model', required=True)
    ap.add_argument('--terrain', action='store_true')
    ap.add_argument('--label', default='policy_example')
    ap.add_argument('--out_video', required=True)
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--cam_distance', type=float, default=5.0)
    ap.add_argument('--cam_elevation', type=float, default=-20.0)
    ap.add_argument('--cam_azimuth', type=float, default=135.0)
    a = ap.parse_args()
    pol = torch.jit.load(a.load_model, map_location='cpu')
    pol.eval()
    run(pol, build_cfg(a.terrain), a)
