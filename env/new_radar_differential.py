import gymnasium as gym
import numpy as np

' ===================================== radar train environment ===================================== '


class RadarEnvForTrain(gym.Env):
    """加速度受限的雷达规避环境（机器狗中层平面运动近似）。

    策略输出车体坐标系的期望 ``[v_cmd, omega_cmd]``。环境不再建模左右轮，
    而是直接限制实际纵向加速度、角加速度和总平面加速度
    ``sqrt((dv/dt)^2 + (v * omega)^2)``。这样适合高层雷达规避和最短路径
    决策，同时保留机器狗在实际速度变化和转向时的动力学约束。
    """

    def __init__(self):
        self.area_len = 150
        # parameterized detection model of radar
        self.c1 = 1
        self.c2 = 5e-6
        self.rcs = 0.05

        self.dt = 0.1  # 时间间隔
        self.pt = 0  # 探测率
        self.pd_thresh = 0.7
        self.pr_thresh = -np.log(1 - self.pd_thresh)

        # episode结束后重置
        self.t_num = 0  # 时间步数，时间t=t_num*dt
        self.p_r = 0  # 累计概率

        self.uav_pos = None                     # 无人机位置
        self.uav_psi = None                     # 无人机的朝向角，与x正方向的夹角，逆正顺负
        self.uav_vel = 10.0                     # 当前线速度；初值 10 仅用于计算 t_thresh
        self.uav_omega = 0.0                    # 当前角速度
        # 车体运动指令边界
        self.uav_vel_min = -5.0                 # m/s，允许低速倒车
        self.uav_vel_max = 15.0                 # m/s
        self.uav_omega_max = np.pi / 4          # rad/s，车体最大角速度
        # 加速度约束：纵向切向、总平面以及角加速度
        self.uav_long_accel_max = 4.0            # m/s^2，|dv/dt| 上限
        self.uav_total_accel_max = 4.0            # m/s^2，总平面加速度上限
        self.uav_omega_accel_max = 3.0           # rad/s^2，|domega/dt| 上限
        self.des_pos = np.array([140, 140])     # 目标点位置
        self.pos_rel_des_max = None             # 相对终点的最大距离

        self.radar_pos = None
        self.radar_num = None
        self.radar_range = 20

        self.t_thresh = 2 * self.des_pos[0] / self.dt / self.uav_vel + 200
        self.max_radar_num = 5
        self.radar_interval = 30

        self.waypoint = None
        self.waypoint_range = 5
        self.waypoint_state = None

        self.scale_delta_d = 6          # 接近系数
        self.scale_reach = 200          # 到达系数
        self.scale_time = 0.5           # 时间系数
        self.scale_border = 200         # 越界惩罚系数（正值）
        self.scale_detect_rate = 0.1    # 探测率系数
        self.scale_exposure = 200       # 暴露系数
        self.scale_path = 1.0           # 实际路径长度惩罚系数（米）

        # 机器狗中层运动指令：动作 = 期望车体 [v_cmd, omega_cmd]
        action_low = np.array([self.uav_vel_min, -self.uav_omega_max], dtype=np.float32)
        action_high = np.array([self.uav_vel_max, self.uav_omega_max], dtype=np.float32)
        self.action_space = gym.spaces.Box(low=action_low, high=action_high)

        # 状态：相对终点x,y、朝向、实际线速度、实际角速度、
        # 瞬时探测率、累积概率 + 5台雷达方向(10) = 17。
        # 雷达方向分量的取值范围是 [-1, 1]，不能继续声明成 [0, 1]。
        self.observation_dim = 7 + 2 * self.max_radar_num
        observation_low = np.array(
            [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            + [-1.0, -1.0] * self.max_radar_num,
            dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            low=observation_low,
            high=np.ones(self.observation_dim, dtype=np.float32),
            dtype=np.float32)

        # 所有采样都通过实例自己的随机数生成器，保证 reset(seed=...) 可复现。
        self.np_random = np.random.default_rng()

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        # 计数清空
        self.t_num = 0
        self.p_r = 0
        self.path_length = 0.0
        # 重置环境
        self.reset_uav()
        self.reset_radar()
        self.reset_waypoint()
        self.update_pt()

        # 固定 reset 时的相对位置尺度；使用绝对值并对零分量做保护，避免除零。
        self.pos_rel_des_max = np.maximum(np.abs(self.des_pos - self.uav_pos), 1e-6)
        observation = self.cal_states()
        info = {}
        return observation, info

    def step(self, action):
        # ---- 动作解包与裁剪 ----
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"环境需要形状为 {self.action_space.shape} 的 [v, omega] 动作，"
                f"实际收到形状 {action.shape}。旧的 Dubins 一维动作/模型不能继续使用。")
        if not np.all(np.isfinite(action)):
            raise ValueError("动作 [v, omega] 必须是有限数值。")
        v_cmd = float(np.clip(action[0], self.uav_vel_min, self.uav_vel_max))
        omega_cmd = float(np.clip(action[1], -self.uav_omega_max, self.uav_omega_max))

        d_now = np.linalg.norm(self.uav_pos - self.des_pos)
        v_prev = self.uav_vel
        omega_prev = self.uav_omega

        # ---- 先施加纵向加速度和角加速度上限 ----
        v_candidate = float(np.clip(
            v_prev + np.clip(v_cmd - v_prev,
                             -self.uav_long_accel_max * self.dt,
                             self.uav_long_accel_max * self.dt),
            self.uav_vel_min, self.uav_vel_max))
        omega_candidate = float(np.clip(
            omega_prev + np.clip(omega_cmd - omega_prev,
                                 -self.uav_omega_accel_max * self.dt,
                                 self.uav_omega_accel_max * self.dt),
            -self.uav_omega_max, self.uav_omega_max))

        # ---- 再施加总平面加速度上限 ----
        # 车体平面加速度由切向加速度 dv/dt 和向心加速度 v*omega 合成。
        # 若同时请求强加减速和强转向，将两者相对上一状态的增量统一缩放，
        # 保证不会突破总加速度，同时仍满足纵向/角加速度上限。
        a_long_candidate = (v_candidate - v_prev) / self.dt
        centripetal_candidate = abs(v_candidate * omega_candidate)
        total_candidate = float(np.hypot(a_long_candidate, centripetal_candidate))
        if total_candidate > self.uav_total_accel_max + 1e-12:
            lower, upper = 0.0, 1.0
            for _ in range(20):
                scale = 0.5 * (lower + upper)
                v_test = v_prev + scale * (v_candidate - v_prev)
                omega_test = omega_prev + scale * (omega_candidate - omega_prev)
                a_long_test = (v_test - v_prev) / self.dt
                total_test = float(np.hypot(a_long_test, abs(v_test * omega_test)))
                if total_test <= self.uav_total_accel_max:
                    lower = scale
                else:
                    upper = scale
            acceleration_scale = lower
        else:
            acceleration_scale = 1.0
        self.uav_vel = float(
            v_prev + acceleration_scale * (v_candidate - v_prev))
        self.uav_omega = float(
            omega_prev + acceleration_scale * (omega_candidate - omega_prev))

        # ---- 运动学更新（保持先更新位置、再更新朝向的顺序）----
        self.t_num += 1
        self.uav_pos[0] += self.uav_vel * np.cos(self.uav_psi) * self.dt
        self.uav_pos[1] += self.uav_vel * np.sin(self.uav_psi) * self.dt
        self.uav_psi += self.uav_omega * self.dt
        if self.uav_psi > 2 * np.pi:  # [0, 2pi]
            self.uav_psi -= 2 * np.pi
        elif self.uav_psi < 0:
            self.uav_psi += 2 * np.pi

        # 梯形积分
        old_pt = self.pt
        self.update_pt()
        new_pt = self.pt
        self.p_r += 0.5 * (old_pt + new_pt) * self.dt
        step_length = abs(self.uav_vel) * self.dt
        self.path_length += step_length

        d_next = np.linalg.norm(self.uav_pos - self.des_pos)

        timeout_flag = self.t_num > self.t_thresh                                       # 超时
        cross_border_flag = bool(np.any((self.uav_pos < 0) | (self.uav_pos > self.area_len)))  # x/y 任一坐标越界
        exposure_flag = self.p_r > self.pr_thresh                                       # 暴露
        reach_flag = (not timeout_flag) and (not exposure_flag) and (not cross_border_flag) and (d_next < 10)
        done = timeout_flag or cross_border_flag or exposure_flag or reach_flag          # 超时、越界、暴露、到达都终止

        observation = self.cal_states()

        r_delta_d = - self.scale_delta_d * (d_next - d_now)             # 奖励靠近终点
        r_reach = self.scale_reach * reach_flag                         # 奖励到达终点
        r_time = - self.scale_time * self.dt                            # 惩罚绕圈
        r_path = - self.scale_path * step_length                        # 显式惩罚实际路径长度
        r_cross_border = - self.scale_border * cross_border_flag        # 惩罚越界
        r_detection = - self.scale_detect_rate * self.pt                # 惩罚被探测
        r_exposure = - self.scale_exposure * exposure_flag              # 惩罚暴露
        reward = (r_delta_d + r_reach + r_time + r_path
                  + r_cross_border + r_detection + r_exposure)

        terminated = bool(done)
        truncated = False
        linear_acceleration = (self.uav_vel - v_prev) / self.dt
        angular_acceleration = (self.uav_omega - omega_prev) / self.dt
        centripetal_acceleration = abs(self.uav_vel * self.uav_omega)
        total_acceleration = float(np.hypot(
            linear_acceleration, centripetal_acceleration))
        info = {'reach': reach_flag, 'timeout': timeout_flag, 'exposure': exposure_flag,
                'cross_border': cross_border_flag,
                'total time steps': self.t_num, 'cumulative probability': self.p_r,
                'path_length': self.path_length,
                'v_cmd': v_cmd, 'omega_cmd': omega_cmd,
                'linear_velocity': self.uav_vel, 'angular_velocity': self.uav_omega,
                'linear_acceleration': linear_acceleration,
                'centripetal_acceleration': centripetal_acceleration,
                'total_acceleration': total_acceleration,
                'angular_acceleration': angular_acceleration,
                'acceleration_scale': acceleration_scale}
        return observation, reward, terminated, truncated, info

    def cal_states(self):
        pos_rel_des = self.des_pos - self.uav_pos
        pos_rel_des_norm = np.clip(pos_rel_des / self.pos_rel_des_max, -1.0, 1.0)
        psi_norm = np.clip(self.uav_psi / (2 * np.pi), 0.0, 1.0)
        denom = max(self.uav_vel_max - self.uav_vel_min, 1e-8)
        v_norm = np.clip((self.uav_vel - self.uav_vel_min) / denom, 0.0, 1.0)  # ∈ [0,1]
        omega_norm = np.clip(
            (self.uav_omega + self.uav_omega_max) / (2 * self.uav_omega_max), 0.0, 1.0)

        states = [pos_rel_des_norm[0], pos_rel_des_norm[1], psi_norm,
                  v_norm, omega_norm,
                  np.clip(self.pt, 0.0, 1.0), np.clip(self.p_r / self.pr_thresh, 0.0, 1.0)]
        # 以下状态并不包含相对雷达距离，不能反映pt
        for i in range(self.radar_num):
            pos_rel_radar = self.radar_pos[i] - self.uav_pos
            des_rel_radar = np.linalg.norm(pos_rel_radar)
            if des_rel_radar > 0:
                pos_rel_radar_norm = pos_rel_radar / des_rel_radar
            else:
                pos_rel_radar_norm = pos_rel_radar
            states.append(pos_rel_radar_norm[0])
            states.append(pos_rel_radar_norm[1])
        for _ in range(2 * (self.max_radar_num - self.radar_num)):
            states.append(0)
        return np.clip(np.array(states, dtype=np.float32),
                       self.observation_space.low, self.observation_space.high)

    def reset_uav(self):
        self.uav_pos = self.np_random.random(2) * 20
        self.uav_psi = self.np_random.random() * 2 * np.pi
        self.uav_vel = 0.0
        self.uav_omega = 0.0

    def reset_radar(self):
        self.radar_num = 1
        self.random_radar()

    def reset_waypoint(self):
        vec1 = self.des_pos - self.uav_pos                      # 起点指向终点的向量 v1
        radar_pos = np.asarray(self.radar_pos)                  # 雷达坐标
        constant = radar_pos @ vec1                             # 投影求向终点的偏移量
        sorted_indices = np.argsort(constant)                   # 从小到大排序偏移量的索引
        radar_pos_sorted = radar_pos[sorted_indices]            # 从左到右排序雷达

        vec2 = vec1[::-1] * np.array([-1, 1])                   # 垂直 v1 的向量 v2
        vec2_norm = vec2 / np.linalg.norm(vec2)                 # 单位向量 e2
        p1 = radar_pos_sorted + self.radar_range * vec2_norm    # 广播操作
        p2 = radar_pos_sorted - self.radar_range * vec2_norm
        self.waypoint = np.concatenate([p1, p2], axis=0)
        self.waypoint_state = np.zeros(2 * self.radar_num)

    def random_radar(self):
        radar_pos = []
        for _ in range(self.radar_num):
            while True:
                alt_pos = np.array([30, 30]) + self.np_random.random(2) * 90
                # 备选位置满足与已选位置的距离大于给定值，则跳出循环
                if len(radar_pos) == 0 or not any(
                        np.linalg.norm(alt_pos - temp_pos) < self.radar_interval for temp_pos in radar_pos):
                    radar_pos.append(alt_pos)
                    break
        self.radar_pos = radar_pos

    def cal_pt(self, r):
        pt = 1 / (1 + (self.c2 * r ** 4 / self.rcs) ** self.c1)
        return pt

    def update_pt(self):
        temp = 1
        for i in range(self.radar_num):
            d_i = np.linalg.norm(self.uav_pos - self.radar_pos[i])
            if d_i < self.radar_range:
                temp *= (1 - self.cal_pt(d_i))  # 不被发现的瞬时概率
        self.pt = 1 - temp  # 被发现的瞬时概率


class RadarEnvForTrainChild(RadarEnvForTrain):
    def __init__(self):
        super().__init__()
        # Child 覆盖了 reset_radar，不会执行父类的 radar_num=1 默认设置。
        self.radar_num = 1

    def reset_radar(self):
        self.random_radar()

    def set_radar_num(self, radar_num: int):
        self.radar_num = radar_num
        return self

    def set_radar_range(self, radar_range: int):
        self.radar_range = radar_range
        return self

    def set_p_thresh(self, pd_thresh: float):
        self.pd_thresh = pd_thresh
        self.pr_thresh = -np.log(1 - self.pd_thresh)
        return self
