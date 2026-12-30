import os
import glob
import random
from datetime import datetime
from typing import Dict

import numpy as np
import torch
from matplotlib import pyplot as plt

from src.ocp import cal_solution


def set_seed(seed, env_list=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if env_list is not None:
        for env in env_list:
            env.action_space.seed(seed)


def make_dir(directory_path: list[str]):
    assert isinstance(directory_path, list), 'Input must be a list'
    for path in directory_path:
        if not os.path.exists(path):
            os.makedirs(path)


def make_train_path(agent: str = 'SAC'):
    agent_path = f'logs/{agent}'
    max_run_id = 0
    for path in glob.glob(os.path.join(os.path.abspath(agent_path), "*")):
        file_name = path.split(os.sep)[-1]  # 按路径分隔符分割完整路径，存储为一个列表，取最后一个元素即为文件名
        file_index = file_name[:2]
        if file_index.isdigit() and int(file_index) > max_run_id:
            max_run_id = int(file_index)
    date = datetime.strftime(datetime.now(), '%Y%m%d_%H%M%S')
    root_path = f'{agent_path}/{max_run_id + 1:02d}-{date}'
    model_path = os.path.join(root_path, 'model')
    log_path = os.path.join(root_path, 'tensorboard_log')
    return root_path, model_path, log_path


def log_info(file_path, info: Dict[str, float]):
    with open(file_path, 'a') as f:
        for key, value in info.items():
            f.write('%s: %s\n' % (key, str(value)))
        f.write('\n')


def plot_env(fig, ax, start_point, target_point, radar_positions, target_range: float = 10,
             radar_range: float = 20):
    # 绘制起点
    ax.scatter(start_point[0], start_point[1], s=50, marker='o', c='orange', label='initial position')
    # 绘制目标点
    ax.scatter(target_point[0], target_point[1], s=50, marker='*', c='purple', label='desired position')
    circle = plt.Circle(target_point, target_range, color='purple', fill=False, linewidth=2, linestyle='--')
    ax.add_artist(circle)
    # 绘制雷达
    radar_positions = np.asarray(radar_positions)
    ax.scatter(radar_positions[0][0], radar_positions[0][1], s=10, c='r', label='radar')
    for radar_position in radar_positions:
        ax.scatter(radar_position[0], radar_position[1], s=10, c='r')
        circle = plt.Circle(radar_position, radar_range, color='r', fill=False, linewidth=2)
        ax.add_artist(circle)


def plot_traj(fig, ax, trajectory_points, method, color):
    # trajectory_points 是不包含起点的轨迹点集合
    trajectory_points = np.asarray(trajectory_points)
    # 绘制终点
    end_point = trajectory_points[-1]
    ax.scatter(end_point[0], end_point[1], s=50, marker='s', color=color)
    # 绘制轨迹
    trajectory_points_x = trajectory_points[:-1, 0]
    trajectory_points_y = trajectory_points[:-1, 1]
    ax.plot(trajectory_points_x, trajectory_points_y, lw=2, color=color,
            label=f'{method} trajectory')  # Matplotlib 的动态加载机制


def get_rl_traj(env, observation, model):
    pd = []  # 💛💛💛
    t = []  # 💛💛💛

    trajectory_points = []
    information = None

    done = False
    while not done:
        action, _ = model.predict(observation)
        observation, _, terminated, truncated, information = env.step(action)
        done = terminated or truncated
        trajectory_points.append(np.array(env.uav_pos))
        # append 加入的是对应变量或对象的地址，会出现引用覆盖，即所有元素都指向同一个地址，所有元素的值是一样的；如果创建副本就不会发生这个问题
        if not information['reach']:
            if information.get('exposure'):
                information['fail reason'] = 'exposure'
            elif information.get('timeout'):
                information['fail reason'] = 'timeout'
            elif information.get('cross_border'):
                information['fail reason'] = 'cross_border'
        pd.append(1 - np.exp(-information['cumulative probability']))  # 💛💛💛
        t.append(env.dt * information['total time steps'])  # 💛💛💛

    information['detection probability'] = 1 - np.exp(-information['cumulative probability'])
    del information['cumulative probability']

    information['pd'] = pd
    information['t'] = t
    return trajectory_points, information


def get_ocp_traj(radar_pos, des_pos, uav_pos, uav_psi, n):
    # n 是控制间隔数
    solution, information = cal_solution(radar_pos, des_pos, uav_pos, uav_psi)
    vars_all = solution['x'].full().flatten()  # len(vars_all) = (N+1)*dim_state + N*dim_control + dim_J
    points_x_index = np.arange(1, n + 1) * 3
    points_y_index = points_x_index + 1
    points_x, points_y = vars_all[points_x_index], vars_all[points_y_index]
    trajectory_points = np.stack((points_x, points_y), axis=1)

    information['solve time'] = get_solve_time()
    information['detection probability'] = float(solution['g'].full().flatten()[-1])
    return trajectory_points, information


def get_solve_time(offset=0):
    with open('temp/ipopt_log.txt', 'r') as f:
        lines = f.readlines()
    solve_time = float(lines[30 + offset - 1].strip()[54:])
    return solve_time


def eval_model(env, model, eval_path='logs/SAC/00/eval', traj_num=1, comparison=False):
    root_dir_path = f'{eval_path}/radar_{env.radar_num}'
    make_dir([root_dir_path])

    rl_success_num = 0
    rl_success_time = []
    rl_success_pd = []
    rl_failure_num = 0
    rl_failure_info = []

    ocp_success_num = 0
    ocp_success_time = []
    ocp_success_pd = []
    ocp_failure_num = 0
    ocp_solve_time = []

    ocp_trajectory_points = None
    ocp_information = None
    ocp_stats = None

    for i in range(traj_num):
        fig, ax = plt.subplots()
        observation, _ = env.reset()

        flag1 = env.radar_num == 3 and (i == 5)  # or i == 44
        flag2 = env.radar_num == 4 and (i == 70)  # i == 15 or
        flag3 = env.radar_num == 5 and (i == 6)
        if flag2:

            start_point = env.uav_pos
            target_point = env.des_pos
            radar_positions = env.radar_pos
            plot_env(fig, ax, start_point, target_point, radar_positions)

            if comparison:
                # 💚💚💚 result, total time, solve time
                ocp_trajectory_points, ocp_information = get_ocp_traj(radar_positions, target_point, start_point,
                                                                      env.uav_psi,
                                                                      200)  # 开始点和朝向角都是引用，先计算
                ocp_information['solve time'] = get_solve_time(7) if i == 0 and env.radar_num == 3 \
                    else ocp_information['solve time']
            # 💚💚💚 reach, fail reason, total time steps, detection probability
            rl_trajectory_points, rl_information = get_rl_traj(env, observation, model)

            # plot_traj(fig, ax, rl_trajectory_points, 'rl', plt.cm.Set1(1 / 9))
            plot_traj(fig, ax, rl_trajectory_points, 'CL-RL', plt.cm.Set1(1 / 9))
            if comparison:
                # plot_traj(fig, ax, ocp_trajectory_points, 'ocp', 'g')
                plot_traj(fig, ax, ocp_trajectory_points, 'NLP', 'g')

            ax.set_xlim([-30, 180])
            # ax.set_xlim([-30, 180])
            ax.set_ylim([-5, 180])
            # ax.set_ylim([-10, 160])
            ax.set_aspect('equal')
            ax.set_xlabel('x (km)')
            ax.set_ylabel('y (km)')
            ax.legend()

            # 记录数据
            if rl_information['reach']:
                rl_success_num += 1
                total_time = round(rl_information['total time steps'] * env.dt, 1)
                pd = round(rl_information['detection probability'], 3)
                path_length = round(rl_information['path_length'], 2)

                rl_success_time.append(total_time)
                rl_success_pd.append(pd)
                # rl_stats = f'rl succeed, total time: {total_time}, detection probability: {pd}\n'
                rl_stats = (f'CL-RL: total time: {total_time}, path length: {path_length}, '
                            f'detection probability: {pd}\n')
            else:
                rl_failure_num += 1
                reason = rl_information['fail reason']
                rl_failure_info.append(reason)
                rl_stats = f'rl {reason}, path length: {rl_information["path_length"]:.2f}\n'

            if comparison:
                solve_time = round(ocp_information['solve time'], 3)
                ocp_solve_time.append(solve_time)
                if ocp_information['result'] == 'Solve_Succeeded':
                    ocp_success_num += 1
                    total_time = round(ocp_information['total time'], 1)
                    pd = round(ocp_information['detection probability'], 3)
                    ocp_success_time.append(total_time)
                    ocp_success_pd.append(pd)

                    # ocp_stats = f'ocp succeed, total time: {total_time}, detection probability: {pd}, solve time: {solve_time}'
                    ocp_stats = f'NLP solver: total time: {total_time}, detection probability: {pd}, solve time: {solve_time}'
                else:
                    ocp_failure_num += 1
                    ocp_stats = f'ocp fail, solve time: {solve_time}'

            if comparison:
                fig.suptitle(f'{rl_stats}{ocp_stats}')
            else:
                fig.suptitle(f'{rl_stats}')
            # plt.show()
            fig.savefig(f'{root_dir_path}/{i + 1}.png')

            if comparison:
                plot_pd(x1=rl_information['t'], y1=rl_information['pd'],
                        x2=ocp_information['t'], y2=ocp_information['pd'],
                        file_name=f'{root_dir_path}/{i + 1}_pd.png')
            else:
                plot_pd(x1=rl_information['t'], y1=rl_information['pd'],
                        file_name=f'{root_dir_path}/{i + 1}_pd.png')

        plt.close(fig)

    # with open(f'{eval_path}/radar_{env.radar_num}_log.txt', 'w') as f:
    #     f.write(f'rl success num: {rl_success_num}\n')
    #     f.write(f'rl success average time: {np.mean(rl_success_time)}\n')
    #     f.write(f'rl success average probability: {np.mean(rl_success_pd)}\n')
    #     f.write(f'rl timeout num: {rl_failure_info.count('timeout')}\n')
    #     f.write(f'rl exposure num: {rl_failure_info.count('exposure')}\n')
    #     if comparison:
    #         f.write('\n')
    #         f.write(f'ocp success num: {ocp_success_num}\n')
    #         f.write(f'ocp success average time: {np.mean(ocp_success_time)}\n')
    #         f.write(f'ocp success average probability: {np.mean(ocp_success_pd)}\n')
    #         f.write(f'ocp average solve time: {np.mean(ocp_solve_time)}\n')


def plot_pd(x1, y1, file_name, x2=None, y2=None):
    fig, ax = plt.subplots()
    ax.plot(x1, y1, lw=2, color=plt.cm.Set1(1 / 9), label=f'CL-RL')
    ax.scatter(x1[-1], y1[-1], color=plt.cm.Set1(1 / 9), s=10, alpha=0.5, marker='o')
    ax.annotate(f'({x1[-1]:.1f}, {y1[-1]:.2f})',
                xy=(x1[-1], y1[-1]),  # 标注点
                # xytext=(x1[-1] - 3, y1[-1] + 0.07),
                xytext=(x1[-1] + 1, y1[-1] - 0.07),
                arrowprops=dict(arrowstyle='->'))
    x_max = np.ceil(x1[-1])
    if x2 is not None and y2 is not None:
        ax.plot(x2, y2, lw=2, color='g', label=f'NLP')
        ax.scatter(x2[-1], y2[-1], color='g', s=10, alpha=0.5, marker='o')
        ax.annotate(f'({x2[-1]:.1f}, {y2[-1]:.2f})',
                    xy=(x2[-1], y2[-1]),  # 标注点
                    # xytext=(x2[-1] - 3, y2[-1] + 0.07),
                    xytext=(x2[-1] - 4, y2[-1] + 0.07),
                    arrowprops=dict(arrowstyle='->'))
        x_max = max(x_max, np.ceil(x2[-1]))

    # plt.axis('equal')
    ax.set_xlabel('t (s)')
    ax.set_ylabel('cumulative probability')
    ax.set_ylim([-0.1, 1])
    ax.set_xlim([0, x_max])
    plt.legend()
    plt.savefig(file_name)
