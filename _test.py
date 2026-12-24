# coding=gbk
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
from matplotlib import pyplot as plt


def cal_pt(r):
    c1 = 1
    c2 = 5e-6
    rcs = 0.05
    pt_i = np.where(
        r <= np.inf,  # 条件 r >= 0
        1 / (1 + (c2 * r ** 4 / rcs) ** c1),  # 条件为True时的取值
        0  # 条件为False时的取值
    )
    return pt_i


def main1():
    r = np.linspace(0, 40, 1000)
    p = cal_pt(r)
    plt.xlim(0, 30)
    plt.ylim(0, 1)
    plt.xlabel('Distance(km)')
    plt.ylabel('Probability')
    plt.plot(r, p)
    plt.show()


def main2():
    radar_1 = np.array([0, 15])
    radar_2 = -radar_1
    uav_y = np.arange(0, 20, 0.01)
    uav_x = np.zeros_like(uav_y)
    uav = np.column_stack((uav_x, uav_y))
    r1 = np.linalg.norm(uav - radar_1, axis=1)
    r2 = np.linalg.norm(uav - radar_2, axis=1)
    p1 = cal_pt(r1)
    p2 = cal_pt(r2)

    p_both = 1 - (1 - p1) * (1 - p2)
    p_one = 1 - (1 - p1)
    plt.plot(uav_y, p_both, label='both influence')
    # plt.plot(uav_y, p_one, label='one influence')
    plt.legend()
    plt.show()


def main3():
    start = np.array([0, 0])
    goal = np.array([100, 90])
    radar_pos = [np.array([30, 70]), np.array([10, 20]), np.array([90, 40]), ]
    radar_pos = np.array(radar_pos)
    r = 20
    vec = goal - start

    a = radar_pos @ vec
    sorted_indices = np.argsort(a)
    # a_sorted = a[sorted_indices]
    radar_pos_sorted = radar_pos[sorted_indices]

    vertical_vec = vec[::-1] * np.array([-1, 1])
    vertical_vec_norm = vertical_vec / np.linalg.norm(vertical_vec)
    p1 = radar_pos_sorted + r * vertical_vec_norm
    p2 = radar_pos_sorted - r * vertical_vec_norm
    point = np.concatenate([p1, p2], axis=0)
    print(point)

    fig, ax = plt.subplots()

    plt.plot([start[0], goal[0]], [start[1], goal[1]])
    for radar in radar_pos:
        circle = plt.Circle(radar, r, color='red', fill=False, linewidth=2, linestyle='-')
        ax.add_artist(circle)
    for p in point:
        ax.scatter(p[0], p[1], s=10, marker='o', c='g')
        circle = plt.Circle(p, 7, color='red', fill=False, linewidth=2, linestyle='-')
        ax.add_artist(circle)

    plt.axis('equal')
    plt.show()


def main4():
    k = 0.05

    def f(x):
        return 1 / (1 + np.exp(k * (x - 100)))

    x = np.arange(0, 250, 0.1)
    y = 10 * f(x) - 0.18

    delta = 1e-3
    print(np.where((y > -delta) & (y < delta)))
    print(x[np.where((y > -delta) & (y < delta))])

    plt.plot(x, y)
    plt.show()


def main():
    # ap = ArgsParser()
    # ap.get_args('')
    # args = ap.args
    # print(args.seed)
    # ap.save_args('config1.txt')

    # radar_pos = np.array([[0, 15], [0, -15]])
    # des_pos = [20, 0]
    # uav_pos = [-20, 0]
    # uav_psi = 0
    # solution = cal_solution(radar_pos, des_pos, uav_pos, uav_psi)
    # fig = plt_solution(solution, radar_pos, des_pos, uav_pos)
    # plt.show()
    main1()


if __name__ == '__main__':
    main()
