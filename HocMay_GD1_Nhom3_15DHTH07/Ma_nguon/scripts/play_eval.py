import isaacgym
from isaacgym import gymapi
import os, sys, time
import numpy as np
import pandas as pd
import torch, imageio
from tqdm import tqdm

sys.path.append('/kaggle/working/humanoid-gym')
import humanoid.envs
from humanoid.utils import get_args, task_registry

COND = os.environ.get('HR07_COND', 'flat')
POLICY_PATH = os.environ['HR07_POLICY']
LABEL = os.environ.get('HR07_LABEL', 'policy_example')
OUT_VIDEO, OUT_CSV = os.environ['HR07_OUT_VIDEO'], os.environ['HR07_OUT_CSV']
TARGET_VX, SIM_DURATION_S, W, H = 0.4, 8.0, 1280, 720


def play(args):
    args.headless, args.compute_device_id, args.graphics_device_id = True, 0, 0
    env_cfg, _ = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = 1
    env_cfg.sim.use_gpu_pipeline = True
    env_cfg.noise.add_noise = False
    for k in ('push_robots', 'randomize_friction', 'randomize_base_mass'):
        if hasattr(env_cfg.domain_rand, k):
            setattr(env_cfg.domain_rand, k, False)
    if hasattr(env_cfg.domain_rand, 'joint_angle_noise'):
        env_cfg.domain_rand.joint_angle_noise = 0.0

    if COND == 'terrain':
        env_cfg.terrain.mesh_type, env_cfg.terrain.curriculum = 'trimesh', False
        env_cfg.terrain.num_rows, env_cfg.terrain.num_cols, env_cfg.terrain.max_init_terrain_level = 5, 5, 4
    else:
        env_cfg.terrain.mesh_type = 'plane'

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()
    policy = torch.jit.load(POLICY_PATH, map_location=env.device)
    policy.eval()

    cp = gymapi.CameraProperties()
    cp.width, cp.height, cp.horizontal_fov = W, H, 75.0
    cam = env.gym.create_camera_sensor(env.envs[0], cp)

    os.makedirs(OUT_VIDEO, exist_ok=True)
    os.makedirs(OUT_CSV, exist_ok=True)
    ts = time.strftime('%Y%m%d_%H%M%S')
    prefix = f'v3_isaac_{COND}_{LABEL}'
    vid_path, csv_path = f'{OUT_VIDEO}/{prefix}_video_{ts}.mp4', f'{OUT_CSV}/{prefix}_metrics_{ts}.csv'
    writer = imageio.get_writer(vid_path, fps=max(1, int(round(1.0 / env.dt))), macro_block_size=1)

    metrics, reset_count = [], 0
    for i in tqdm(range(int(round(SIM_DURATION_S / env.dt))), desc=f'Isaac-{COND}'):
        with torch.no_grad():
            actions = policy(obs.detach())
        env.commands[:, 0], env.commands[:, 1:4] = TARGET_VX, 0.0
        obs, _, _, dones, _ = env.step(actions.detach())
        reset_count += int(dones.any())

        root = env.root_states[0, :3].detach().cpu().numpy()
        env.gym.set_camera_location(
            cam, env.envs[0],
            gymapi.Vec3(float(root[0] + 3.5), float(root[1] - 3.5), float(root[2] + 2.0)),
            gymapi.Vec3(float(root[0]), float(root[1]), float(root[2] * 0.6))
        )
        env.gym.fetch_results(env.sim, True)
        env.gym.step_graphics(env.sim)
        env.gym.render_all_camera_sensors(env.sim)
        img = env.gym.get_camera_image(env.sim, env.envs[0], cam, gymapi.IMAGE_COLOR)
        writer.append_data(np.reshape(img, (H, W, 4))[..., :3])

        metrics.append({
            'time_step': round(i * env.dt, 4), 'target_vx': TARGET_VX,
            'actual_vx': round(env.base_lin_vel[0, 0].item(), 4),
            'base_x': round(float(root[0]), 4), 'base_y': round(float(root[1]), 4), 'base_z': round(float(root[2]), 4),
            'knee_q': round(env.dof_pos[0, 4].item(), 4), 'knee_dq': round(env.dof_vel[0, 4].item(), 4),
        })
    writer.close()

    df = pd.DataFrame(metrics)
    df.to_csv(csv_path, index=False)
    err = (df['actual_vx'] - df['target_vx']).abs()
    print(f'[ISAAC {COND.upper()} - {LABEL}] Resets: {reset_count} | MAE(8s): {err.mean():.4f} | MAE(>1s): {err[df["time_step"] > 1.0].mean():.4f}')


if __name__ == '__main__':
    play(get_args())
