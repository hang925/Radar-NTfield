import os

import matplotlib.pyplot as plt

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch.nn as nn
from stable_baselines3 import SAC

from src.utils import set_seed, eval_model
from env.Radar import *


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


# 终端执行，改版了文件夹输入的形式
# tensorboard --logdir "D:\Program Files\Documents\Python\My_Planning\logs\SAC\20250523-184101\data"
# tensorboard --logdir ./logs/SAC
if __name__ == '__main__':
    set_seed(1)
    rc1 = RadarEnvForTrainChild().set_radar_num(1)
    rc2 = RadarEnvForTrainChild().set_radar_num(2)
    rc3 = RadarEnvForTrainChild().set_radar_num(3)
    rc4 = RadarEnvForTrainChild().set_radar_num(4)
    rc5 = RadarEnvForTrainChild().set_radar_num(5)
    env_list = [rc3, rc4, rc5]

    date = 'nice'
    path = os.path.join(os.path.abspath(f'logs/SAC/{date}'))
    model = get_model(path, model_name="best_model", seed=1)

    for i, env in enumerate(env_list):
        eval_model(env, model, eval_path=f'logs/SAC/{date}/eval/basic', traj_num=100, comparison=True)
