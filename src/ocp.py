import casadi as ca
import numpy as np

# 定义常数
N = 200  # 控制间隔数
v = 10  # 固定线速度
c_1 = 1
c_2 = 5e-6
rcs = 0.05
epsilon = 0.7  # 允许的最大探测概率


def cal_pt(state, radar_pos):
    temp = 1
    for pos in radar_pos:
        r_i = ca.norm_2(state-pos)
        p_i = ca.if_else(r_i < 20,
                         1 / (1 + (c_2 * r_i ** 4 / rcs) ** c_1),
                         0)
        temp *= 1 - p_i
    p_t = 1 - temp
    return p_t


def cal_solution(radar_pos, des_pos, uav_pos, uav_psi):
    xf, yf = des_pos
    x0, y0 = uav_pos
    theta0 = uav_psi

    # 创建优化变量
    X = ca.SX.sym('X', 3, N + 1)  # 状态 [x, y, theta]
    U = ca.SX.sym('U', 1, N)  # 控制输入 [omega]
    T = ca.SX.sym('T')  # 总时间

    # 创建NLP变量向量
    w = []
    w0 = []
    lbw = []
    ubw = []

    # 1. 添加状态和控制变量
    for k in range(N + 1):
        w += [X[:, k]]
        if k == 0:
            # 初始状态
            # 角度边界设为[0, 2*pi]而非[-2*pi, 2*pi]的原因：
            # 1. 提供更大的搜索空间：[-2π, 2π]比[0, 2π]提供了更宽的范围，允许角度在优化过程中有更多变化余地
            # 2. 避免绕圈问题：较宽的范围减少了因角度边界限制而导致的次优路径可能性
            # 3. 数值稳定性：减少角度在优化过程中的突变，提高数值计算的稳定性
            lbw += [x0, y0, theta0]
            ubw += [x0, y0, theta0]
            w0 += [x0, y0, theta0]  # 使用常量定义的初始角度
        elif k == N:
            # 终端状态
            eps = 7
            lbw += [xf - eps, yf - eps, -2 * np.pi]
            ubw += [xf + eps, yf + eps, 2 * np.pi]
            w0 += [xf, yf, theta0]  # 终端角度可以是任意值，这里使用初始角度作为初始猜测
        else:
            # 中间状态
            # lbw += [-np.inf, -np.inf, -2 * np.pi]
            # ubw += [np.inf, np.inf, 2 * np.pi]
            lbw += [-xf, -yf, -2 * np.pi]  # 💛💛💛求解速度更快
            ubw += [2*xf, 2*yf, 2 * np.pi]
            w0 += [k * xf / N, k * yf / N, theta0]  # 初始化轨迹

    # 2. 设置控制输入变量U的边界和初始猜测值
    for k in range(N):
        w += [U[:, k]]
        lbw += [-np.pi / 4]
        ubw += [np.pi / 4]
        w0 += [0]

    # 3. 设置总时间变量T的边界和初始猜测值
    w += [T]
    lbw += [0.1]
    ubw += [100]
    w0 += [30]

    # 4. 构建代价函数和约束
    J = T  # 最小化总时间

    g = []
    lbg = []
    ubg = []

    dt = T / N  # T为优化变量，N为固定控制间隔

    # 在计算大量小概率乘积时，直接相乘可能导致数值下溢（结果小到超出浮点数精度范围）
    # 通过取对数将乘法转换为加法，避免连续乘法带来的数值不稳定性，并保持更好的数值精度
    log_total_undetected_probability = 0  # 初始值为log(1) = 0

    # 5. 动力学约束和雷达探测概率约束
    for k in range(N):
        # 当前状态和控制
        x_k = X[:, k]
        u_k = U[:, k]
        x_k1 = X[:, k + 1]

        # Dubins车动力学
        dx = v * ca.cos(x_k[2])
        dy = v * ca.sin(x_k[2])
        dtheta = u_k[0]

        x_next = x_k + ca.vertcat(dx, dy, dtheta)*dt

        # 动力学约束
        eps = 1e-8  # 小的容差值
        g += [x_next - x_k1]
        lbg += [-eps, -eps, -eps]
        ubg += [eps, eps, eps]

        # 梯形积分：(p_k + p_{k+1}) / 2 * dt
        p_k = cal_pt(x_k[:2], radar_pos)
        p_k1 = cal_pt(x_k1[:2], radar_pos)
        segment_undetected_probability = 1 - (p_k + p_k1) * dt / 2
        # 在对数空间中进行计算，避免连续乘法带来的数值不稳定性
        log_segment_undetected_probability = ca.log(segment_undetected_probability)
        log_total_undetected_probability += log_segment_undetected_probability

        # 稀疏检查：每隔5个时间步检查一次累积探测概率
        if k % 5 == 0:
            # 整条轨迹被发现的概率 = 1 - exp(log(total_undetected_probability))
            total_detection_probability = 1 - ca.exp(log_total_undetected_probability)
            g += [total_detection_probability]
            lbg += [-np.inf]
            ubg += [epsilon]

    total_detection_probability = 1 - ca.exp(log_total_undetected_probability)
    g += [total_detection_probability]
    lbg += [-np.inf]
    ubg += [epsilon]

    # 创建NLP求解器
    nlp = {
        'f': J,
        'x': ca.vertcat(*w),
        'g': ca.vertcat(*g)
    }
    # 设置求解器参数
    # https://coin-or.github.io/Ipopt/OPTIONS.html
    opts = {
        'print_time': 0,  # 各部分详细的时间
        'ipopt.tol': 1e-6,  # 优化收敛容差
        # 'ipopt.acceptable_tol': 1e-4,   # 可接受的收敛容差
        'ipopt.max_iter': 3000,  # 最大迭代次数 3000
        # 'ipopt.acceptable_obj_change_tol': 1e-5,  # 可接受的目标函数变化

        # Output
        'ipopt.print_level': 0,  # best 3 default 5
        'ipopt.output_file': 'temp/ipopt_log.txt',
        'ipopt.file_print_level': 3,
        # 不存在的选项：file_append
        # 'ipopt.print_user_options': 'yes',  # 打印设置的opts参数
        # 'ipopt.print_options_documentation': 'yes',  # 不知道是什么作用，但是知道是不需要的信息
        # 'ipopt.print_timing_statistics': 'yes',  # 详细的时间统计信息
        # 'ipopt.print_options_mode': 'Doxygen',  # 不知道是什么作用
        # 'ipopt.print_advanced_options': 'yes',  # 没看到作用在哪
        # 'ipopt.print_info_string': 'yes',  # 没看到作用在哪
        # inf_pr_output、print_frequency_iter、print_frequency_time 一看就没用

        'ipopt.mu_strategy': 'adaptive',  # 更新障碍参数的策略，默认是单调monotone
        # 'ipopt.nlp_scaling_method': 'gradient-based',  # 基于梯度的自动缩放
        # 'ipopt.bound_relax_factor': 1e-8,  # 边界松弛因子
        # 'ipopt.linear_solver': 'mumps',  # 默认值，如果有HSL可尝试'ma27'或'ma57'
        # 'ipopt.mu_init': 1e-1,  # 初始障碍参数
        # 'ipopt.mu_min': 1e-11,  # 最小障碍参数
        # 'ipopt.constr_viol_tol': 1e-6,  # 约束违反容差
        # 'ipopt.compl_inf_tol': 1e-4,  # 互补松弛条件容差
        # 'ipopt.warm_start_init_point': 'yes',
        # 'ipopt.warm_start_bound_push': 1e-9,
        # 'ipopt.warm_start_mult_bound_push': 1e-9,

    }
    solver = ca.nlpsol('my_solver', 'ipopt', nlp, opts)

    # print(solver.print_options())
    solution = solver(
        x0=w0,
        lbx=lbw,
        ubx=ubw,
        lbg=lbg,
        ubg=ubg
    )
    information = {'result': solver.stats()['return_status'], 'total time': float(solution['f'].full().flatten())}

    g = solution['g'].full().flatten()
    information['pd'] = g[3::16]
    information['pd'] = np.insert(information['pd'], 0, 0)
    information['t'] = np.arange(0, len(g)/16) * information['total time'] / N * 5
    return solution, information  # f, g, lam_g, lam_p, lam_x, x

