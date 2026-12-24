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
        self.uav_vel = 10                       # 无人机线速度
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

        action_high = np.pi / 4 * np.ones(1, dtype=np.float32)
        # 手动归一化后应该设置观测空间 [0, 1]，实测没有影响
        self.observation_space = gym.spaces.Box(low=np.zeros(15, dtype=np.float32), high=np.ones(15, dtype=np.float32))
        self.action_space = gym.spaces.Box(low=-action_high, high=action_high)  # 动作空间，重写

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
        # action: (action_dim, )
        d_now = np.linalg.norm(self.uav_pos - self.des_pos)

        # update position of uav, uav_vel = action[1]
        self.t_num += 1
        self.uav_pos[0] += self.uav_vel * np.cos(self.uav_psi) * self.dt
        self.uav_pos[1] += self.uav_vel * np.sin(self.uav_psi) * self.dt
        self.uav_psi += action[0] * self.dt  # 即便action是一维，输入的采样值也是array，导致uav_psi变为array后续处理麻烦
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
        cross_border_flag = sum((self.uav_pos < 0) & (self.uav_pos > self.area_len))    # 越界
        exposure_flag = self.p_r > self.pr_thresh                                       # 暴露
        reach_flag = (not timeout_flag) and (not exposure_flag) and (d_next < 10)       # 未超时和暴露的前提下，接近才算到达
        done = timeout_flag or cross_border_flag or exposure_flag or reach_flag         # 超时、越界、暴露，到达都要终止
        done = timeout_flag or exposure_flag or reach_flag

        """ ======================================================================================================== """
        observation = self.cal_states()

        r_delta_d = - self.scale_delta_d * (d_next - d_now)             # 奖励靠近终点
        r_reach = self.scale_reach * reach_flag                         # 奖励到达终点
        r_time = - self.scale_time * self.dt                            # 惩罚绕圈
        r_cross_border = - self.scale_border * cross_border_flag        # 惩罚越界
        # 越界惩罚有助于收敛到最优的策略，因为最优轨迹一定是在某个区域内，策略必然不能使智能体突破这个区域
        # 矩形的区域限制更加泛化一些
        r_detection = - self.scale_detect_rate * self.pt                # 惩罚被探测
        r_exposure = - self.scale_exposure * exposure_flag              # 惩罚暴露
        reward = r_delta_d + r_reach + r_time + r_cross_border + r_detection + r_exposure

        terminated = done
        truncated = False
        info = {'reach': reach_flag, 'timeout': timeout_flag, 'exposure': exposure_flag,
                'total time steps': self.t_num, 'cumulative probability': self.p_r}
        # https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html
        return observation, reward, terminated, truncated, info

    def cal_states(self):
        pos_rel_des = self.des_pos - self.uav_pos
        pos_rel_des_norm = pos_rel_des / self.pos_rel_des_max
        psi_norm = self.uav_psi / (2 * np.pi)
        states = [pos_rel_des_norm[0], pos_rel_des_norm[1], psi_norm, self.pt, self.p_r / self.pr_thresh]  # pt不做归一化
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
        return np.array(states, dtype=np.float32)  # 相对终点x,y、朝向角、相对雷达x,y

    def reset_uav(self):
        self.uav_pos = np.random.rand(2) * 20
        self.uav_psi = np.random.rand() * 2 * np.pi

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



