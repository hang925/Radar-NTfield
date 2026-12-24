import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from datetime import datetime
from torch import nn

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback, CallbackList, BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from env.Radar import *
from src.utils import make_train_path


class BaseCallbackChild(BaseCallback):
    def __init__(self):
        super().__init__(verbose=0)

    def _on_step(self) -> bool:
        return True


def eval_callback(eval_env, model_path):
    return EvalCallback(eval_env=eval_env,  # Monitor(env)
                        n_eval_episodes=20,
                        eval_freq=2000,  # 每n次回调以后调用评估函数
                        deterministic=True,
                        verbose=0,
                        callback_after_eval=None,
                        callback_on_new_best=None,  # 每次出现 best 就调用
                        best_model_save_path=model_path)


def make_func_list(func_kwargs_list: list[dict]):
    func_list = []
    rc = RadarEnvForTrainChild()  # 注意多进程/多线程安全问题
    for func_kwargs in func_kwargs_list:
        def aux_func(kw):  # 默认参数kwargs会立即捕获当前循环的kwargs值（而非引用循环变量本身），解决了不加参数时 闭包延迟绑定 所导致的闭包变量共享问题
            def func():  # 在 func() 之外的 rc 只会取循环结束的 rc 应用到 func() 之内
                if 'radar_num' in kw:
                    rc.set_radar_num(kw['radar_num'])
                    if 'pd_thresh' in kw:
                        rc.set_p_thresh(kw['pd_thresh'])
                        if 'radar_range' in kw:
                            rc.set_radar_range(kw['radar_range'])
                else:
                    rc.set_radar_num(1)
                return Monitor(rc)

            return func

        func_list.append(aux_func(func_kwargs))
    return func_list


def main():
    seed = 123
    # 以时间为存储根目录
    root_path, model_path, log_path = make_train_path(agent='SAC')

    pd_thresh = 0.95
    func_list_kwargs = [{'radar_num': 3, 'pd_thresh': pd_thresh},
                        {'radar_num': 4, 'pd_thresh': pd_thresh},
                        {'radar_num': 5, 'pd_thresh': pd_thresh}, ]
    train_env = SubprocVecEnv(make_func_list(func_list_kwargs))

    # policy_kwargs 在类 OffPolicyAlgorithm 中会进行解包用以对象属性赋值，可以传入的值参看类 SACPolicy 的属性
    # policy_kwargs = {'net_arch': [256, 256], 'activation_fn': nn.ReLU}
    agent = SAC('MlpPolicy', train_env,  # Monitor(env)
                learning_rate=3e-4,  # 3e-4
                buffer_size=1_000_000,  # 1_000_000
                # learning_starts=100,
                batch_size=256,  # 256
                # tau=0.005,
                gamma=0.99,  # 0.99
                train_freq=(1, 'step'),  # or n episode, 训练之前 collect_rollouts 的容量
                gradient_steps=1,
                # action_noise=None,
                # replay_buffer_class=None,
                # replay_buffer_kwargs=None,
                # optimize_memory_usage=False,
                # n_steps=1,  # 若大于 1 则是 n 步截断，且采用 NStepReplayBuffer
                # ent_coef="auto",  # 熵正则项 alpha
                # target_update_interval=1,
                target_entropy=-1,  # auto = -dim(action)
                # use_sde=False,
                # sde_sample_freq=-1,
                # use_sde_at_warmup=False,
                # stats_window_size=100,
                tensorboard_log=log_path,
                policy_kwargs=None,  # None
                # verbose=0,
                seed=seed,
                device='cuda:0',
                # _init_setup_model=True
                )

    start_time = datetime.now()
    # 以下是训练设置
    # ===================================================↓↓↓↓↓↓↓↓↓↓===================================================
    total_time_steps = 2_000_000
    agent.learn(total_timesteps=total_time_steps,  # 训练的次数
                callback=CallbackList([eval_callback(train_env, model_path), ]),
                log_interval=total_time_steps,  # 用于执行off_policy_algorithm里面的dump_logs方法，但不需要存储这些日志，所以没有间隔
                # tb_log_name='111',  # 修改了stable_baselines3.common.utils里configure_logger函数，这里填不填已经无所谓
                reset_num_timesteps=False,  # 参阅 utils.configure_logger()
                )

    # ======================== 第二轮 ========================
    pd_thresh = 0.86
    func_list_kwargs = [{'radar_num': 3, 'pd_thresh': pd_thresh},
                        {'radar_num': 4, 'pd_thresh': pd_thresh},
                        {'radar_num': 5, 'pd_thresh': pd_thresh}, ]
    train_env = SubprocVecEnv(make_func_list(func_list_kwargs))

    agent.set_env(train_env)
    agent.learn(total_timesteps=total_time_steps,
                callback=CallbackList([eval_callback(train_env, model_path), ]),
                log_interval=total_time_steps, reset_num_timesteps=False)

    # ======================== 第三轮 ========================
    pd_thresh = 0.7
    func_list_kwargs = [{'radar_num': 3, 'pd_thresh': pd_thresh},
                        {'radar_num': 4, 'pd_thresh': pd_thresh},
                        {'radar_num': 5, 'pd_thresh': pd_thresh}, ]
    train_env = SubprocVecEnv(make_func_list(func_list_kwargs))

    agent.set_env(train_env)
    agent.learn(total_timesteps=total_time_steps,
                callback=CallbackList([eval_callback(train_env, model_path), ]),
                log_interval=total_time_steps, reset_num_timesteps=False)

    # ===================================================↑↑↑↑↑↑↑↑↑↑===================================================

    agent.save(f'{model_path}/final_model')

    end_time = datetime.now()
    execution_time = (end_time - start_time)
    execution_minutes = execution_time.total_seconds() / 60
    execution_hours = execution_minutes / 60
    with open(f"{root_path}/execution_time.txt", "w") as f:
        f.write(f"开始时间: {start_time}\n")
        f.write(f"结束时间: {end_time}\n")
        f.write(f"执行时间（分钟）: {execution_minutes:.4f} 分钟\n")
        f.write(f"执行时间（小时）: {execution_hours:.4f} 小时\n")


if __name__ == '__main__':
    main()

# nohup python main_baselines3.py &> /dev/null &
# nohup python main_baselines3.py > /dev/null 2> error.log &
# ps aux | grep main_baselines3.py
# pkill -f 'main_baselines3'
