import os
import argparse
import glob

import matplotlib.pyplot as plt

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch.nn as nn
from stable_baselines3 import SAC

from src.utils import set_seed, eval_model
from env.new_radar_differential import RadarEnvForTrainChild


def get_model(path, model_name, seed):
    policy_kwargs = {'net_arch': [256, 256],
                     'activation_fn': nn.ReLU,
                     }
    model = SAC.load(path=os.path.join(path, f'model/{model_name}'),  # agent_class = globals()[agent_name]
                     custom_objects={
                         'seed': seed,
                         'policy_kwargs': policy_kwargs
                     })
    return model


# tensorboard --logdir "D:\Program Files\Documents\Python\My_Planning\logs\SAC\20250523-184101\data"
# tensorboard --logdir ./logs/SAC
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default=None,
                        help='logs/SAC 下的训练目录名，例如 03-20261229_153000；默认使用最新的编号目录')
    args = parser.parse_args()

    set_seed(1)
    rc1 = RadarEnvForTrainChild().set_radar_num(1)
    rc2 = RadarEnvForTrainChild().set_radar_num(2)
    rc3 = RadarEnvForTrainChild().set_radar_num(3)
    rc4 = RadarEnvForTrainChild().set_radar_num(4)
    rc5 = RadarEnvForTrainChild().set_radar_num(5)
    env_list = [rc3, rc4, rc5]

    if args.run:
        path = os.path.abspath(os.path.join('logs', 'SAC', args.run))
    else:
        candidates = [p for p in glob.glob(os.path.join('logs', 'SAC', '[0-9][0-9]-*'))
                      if os.path.isdir(os.path.join(p, 'model'))]
        if not candidates:
            raise FileNotFoundError('logs/SAC 下没有找到可评估的训练目录，请先训练或通过 --run 指定目录')
        path = max(candidates, key=os.path.getmtime)
    model = get_model(path, model_name="best_model", seed=1)

    if (model.action_space.shape != rc3.action_space.shape
            or model.observation_space.shape != rc3.observation_space.shape):
        raise ValueError(
            f"模型的动作/观测空间是 {model.action_space.shape}/{model.observation_space.shape}，"
            f"当前加速度受限环境是 {rc3.action_space.shape}/{rc3.observation_space.shape}。")

    for i, env in enumerate(env_list):
        eval_model(env, model, eval_path=os.path.join(path, 'eval', 'basic'),
                   traj_num=100, comparison=True)
