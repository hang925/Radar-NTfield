import gymnasium as gym
import numpy as np

' ===================================== radar train environment ===================================== '


class RadarEnvForTrain(gym.Env):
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
        self.uav_vel = 10.0                     # 当前线速度（差速模型下作为状态量；初值 10 仅用于算 t_thresh）
        self.uav_vel_min = 0.0                  # 最小线速度；允许倒车可设负值，如 -5.0
        self.uav_vel_max = 15.0                 # 最大线速度
        self.uav_omega_max = np.pi / 4          # 最大角速度 (rad/s)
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
        self.scale_border = -200        # 越界系数
        self.scale_detect_rate = 0.1    # 探测率系数
        self.scale_exposure = 200       # 暴露系数

        # 差速驱动：动作 = [线速度 v, 角速度 omega]
        action_low = np.array([self.uav_vel_min, -self.uav_omega_max], dtype=np.float32)
        action_high = np.array([self.uav_vel_max, self.uav_omega_max], dtype=np.float32)
        self.action_space = gym.spaces.Box(low=action_low, high=action_high)

        # 状态：相对终点x,y、朝向、当前线速度、瞬时探测率、累积概率 + 5台雷达方向(10) = 16
        self.observation_space = gym.spaces.Box(
            low=np.zeros(16, dtype=np.float32),
            high=np.ones(16, dtype=np.float32))

    def reset(self, seed=None, options=None):
        # 计数清空
        self.t_num = 0
        self.p_r = 0
        # 重置环境
        self.reset_uav()
        self.reset_radar()
        self.reset_waypoint()
        self.update_pt()

        self.pos_rel_des_max = self.des_pos - self.uav_pos
        observation = self.cal_states()
        info = {}
        return observation, info

    def step(self, action):
        # ---- 差速动作解包与裁剪 ----
        action = np.asarray(action, dtype=np.float32).flatten()
        v_cmd = float(np.clip(action[0], self.uav_vel_min, self.uav_vel_max))
        omega_cmd = float(np.clip(action[1], -self.uav_omega_max, self.uav_omega_max))

        d_now = np.linalg.norm(self.uav_pos - self.des_pos)

        # ---- 运动学更新（保持先更新位置、再更新朝向的顺序）----
        self.t_num += 1
        self.uav_vel = v_cmd
        self.uav_pos[0] += self.uav_vel * np.cos(self.uav_psi) * self.dt
        self.uav_pos[1] += self.uav_vel * np.sin(self.uav_psi) * self.dt
        self.uav_psi += omega_cmd * self.dt
        if self.uav_psi > 2 * np.pi:  # [0, 2pi]
            self.uav_psi -= 2 * np.pi
        elif self.uav_psi < 0:
            self.uav_psi += 2 * np.pi

        # 梯形积分
        old_pt = self.pt
        self.update_pt()
        new_pt = self.pt
        self.p_r += 0.5 * (old_pt + new_pt) * self.dt

        d_next = np.linalg.norm(self.uav_pos - self.des_pos)

        timeout_flag = self.t_num > self.t_thresh                                       # 超时
        cross_border_flag = sum((self.uav_pos < 0) & (self.uav_pos > self.area_len))    # 越界（原代码 & 用错，保留原样以对齐基线）
        exposure_flag = self.p_r > self.pr_thresh                                       # 暴露
        reach_flag = (not timeout_flag) and (not exposure_flag) and (d_next < 10)       # 未超时和暴露的前提下，接近才算到达
        done = timeout_flag or exposure_flag or reach_flag                              # 超时、暴露、到达终止（原代码覆盖掉了越界，保留原样以对齐基线）

        observation = self.cal_states()

        r_delta_d = - self.scale_delta_d * (d_next - d_now)             # 奖励靠近终点
        r_reach = self.scale_reach * reach_flag                         # 奖励到达终点
        r_time = - self.scale_time * self.dt                            # 惩罚绕圈
        r_cross_border = - self.scale_border * cross_border_flag        # 惩罚越界（原代码符号问题，保留原样以对齐基线）
        r_detection = - self.scale_detect_rate * self.pt                # 惩罚被探测
        r_exposure = - self.scale_exposure * exposure_flag              # 惩罚暴露
        reward = r_delta_d + r_reach + r_time + r_cross_border + r_detection + r_exposure

        terminated = done
        truncated = False
        info = {'reach': reach_flag, 'timeout': timeout_flag, 'exposure': exposure_flag,
                'total time steps': self.t_num, 'cumulative probability': self.p_r,
                'v_cmd': self.uav_vel, 'omega_cmd': omega_cmd}
        return observation, reward, terminated, truncated, info

    def cal_states(self):
        pos_rel_des = self.des_pos - self.uav_pos
        pos_rel_des_norm = pos_rel_des / self.pos_rel_des_max
        psi_norm = self.uav_psi / (2 * np.pi)
        denom = max(self.uav_vel_max - self.uav_vel_min, 1e-8)
        v_norm = (self.uav_vel - self.uav_vel_min) / denom              # ∈ [0,1]

        states = [pos_rel_des_norm[0], pos_rel_des_norm[1], psi_norm,
                  v_norm, self.pt, self.p_r / self.pr_thresh]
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
        return np.array(states, dtype=np.float32)

    def reset_uav(self):
        self.uav_pos = np.random.rand(2) * 20
        self.uav_psi = np.random.rand() * 2 * np.pi
        self.uav_vel = 0.0  # 差速模型每步由动作直接设定；这里给初值供 reset 时 cal_states 读取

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
                alt_pos = np.array([30, 30]) + np.random.rand(2) * 90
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