import isaacgym
import os, json
os.environ['WANDB_MODE'] = 'disabled'

from pathlib import Path
from humanoid.envs import *
from humanoid.utils import get_args, task_registry, export_policy_as_jit
from humanoid.utils.helpers import class_to_dict

args = get_args()
args.headless, args.graphics_device_id = True, -1

env_cfg, train_cfg = task_registry.get_cfgs(args.task)
train_cfg.seed = env_cfg.seed = args.seed
env_cfg.terrain.mesh_type, env_cfg.terrain.curriculum = 'plane', False
env_cfg.sim.physx.default_buffer_size_multiplier = 2.0
if hasattr(env_cfg.rewards.scales, 'action_rate'):
    env_cfg.rewards.scales.action_rate = 0.0

save = Path(os.environ['HR07_LOG_ROOT'])
save.mkdir(parents=True, exist_ok=True)
(save / 'requested_config.json').write_text(json.dumps(dict(args=vars(args), env=class_to_dict(env_cfg), train=class_to_dict(train_cfg)), indent=2, default=str))

env, env_cfg = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg, log_root=str(save))
runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)
if runner.writer is not None:
    runner.writer.flush()
    runner.writer.close()

export_policy_as_jit(runner.alg.actor_critic, str(save / 'exported'))
print('POLICY_EXPORTED:', save / 'exported/policy_1.pt', flush=True)
