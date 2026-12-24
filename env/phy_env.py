import numpy as np

from src.envs.schema import POLLUTION_NUM_MAX
from src.experiment.config import EnvConfig, resolve_env_config


class PhyEnv:
    """独立管理物理状态、仿真时钟和每步的碰撞结果。"""

    # 观测的量纲和污染场参数也供短期风险特征使用。
    spawn_region_len = 120
    uav_speed = 10.0
    moving_source_speed = 1.0
    pollution_det_r = 20
    c1 = 1
    c2 = 5e-6
    c3 = 0.05

    def __init__(self, config: EnvConfig | None = None, **overrides):
        config = resolve_env_config(config, overrides)
        self.np_random = np.random.default_rng()
        self.step_count = 0
        # 环境变量
        self.dt = 0.1

        # 无人机 变量
        self.uav_spawn_bounds = np.array([[0, self.spawn_region_len], [0, 10]])
        self._uav_pos = np.zeros(2)
        self._uav_psi = np.float32(0.0)
        self.p_d_max = config.p_d_max
        self.goal_pos = np.array([self.spawn_region_len / 2, 110])
        self.goal_radius = 10

        # 污染源 变量
        self.pollution_spawn_bounds = np.array([[0, self.spawn_region_len], [40, 80]])
        self.pollution_dist_min = 35
        self.pollution_num_max = POLLUTION_NUM_MAX
        self._pollution_pos: np.ndarray
        self.pollution_moving_num = config.pollution_moving_num  # 动态污染源
        self.pollution_move_indices: np.ndarray
        self.pollution_speed: np.ndarray
        self.pollution_dir: np.ndarray
        self._pollution_vel: np.ndarray
        self.pollution_num_range = tuple(config.pollution_num_range)   # 数量变化
        self.pollution_num = POLLUTION_NUM_MAX

        # 障碍物 变量
        self.obstacle_radius = config.obstacle_radius
        self.obstacle_spawn_bounds = np.array([[0, self.spawn_region_len], [20, 100]])
        self.obstacle_dist_min = 32
        self.obstacle_num = config.obstacle_num
        self._obstacle_pos: np.ndarray

        # 缓存变量
        self.prev_p_t: float = 0.0
        self.p_i: float = 0.0

    def reset(self, *, seed: int | np.random.Generator | None = None) -> None:
        """传入整数可独立复现，传入已有生成器可与调用方共享随机序列。"""
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        self.step_count = 0
        self._reset_uav_state()
        self._reset_pollution_state()
        self._reset_obstacle_state()
        self.prev_p_t = self.calc_p_t(self._pollution_pos)

    def step(self, action: np.ndarray) -> bool:
        """推进一个仿真步，返回本步是否发生碰撞。"""
        self.step_count += 1
        self._uav_pos, self._uav_psi, collision = self.advance_uav(
            self._uav_pos, self._uav_psi, action[0], self._obstacle_pos,
        )
        self._pollution_pos, _, current, dose = self.advance_pollution(
            self._uav_pos, self._pollution_pos, self._pollution_vel, self.prev_p_t, self.p_i,
        )
        self.prev_p_t, self.p_i = float(current), float(dose)
        return bool(collision)

    @property
    def elapsed_time(self) -> float:
        return self.step_count * self.dt

    # 外部访问内部属性接口，提供只读值
    @property
    def uav_pos(self):
        return self._uav_pos.copy()

    @property
    def uav_psi(self):
        return float(self._uav_psi)

    @property
    def pollution_pos(self):
        return self._pollution_pos.copy()

    @property
    def pollution_vel(self):
        return self._pollution_vel.copy()

    @property
    def obstacle_pos(self):
        return self._obstacle_pos.copy()

    @property
    def dist2goal(self) -> float:
        return float(np.linalg.norm(self._uav_pos - self.goal_pos))

    @property
    def is_damaged(self) -> bool:
        return self.p_i >= self.p_i_max

    # 无人机 设置，包括位置、航向角、累积辐射概率
    def _reset_uav_state(self):
        # 位置
        self._uav_pos = self.np_random.uniform(self.uav_spawn_bounds[:, 0], self.uav_spawn_bounds[:, 1])
        # 航向角
        self._uav_psi = np.float32(self.np_random.uniform(0, 2 * np.pi))
        # 累积辐射概率
        self.p_i_max = float(-np.log(1 - self.p_d_max))
        self.p_i = 0.0

    def advance_uav(self, start, heading, turn_rate, obstacles):
        """先沿原航向飞行再转向。位置末维为坐标，单局与批量共用相同的积分顺序。"""
        direction = np.array([np.cos(heading), np.sin(heading)]).T
        end = start + self.uav_speed * direction * self.dt
        heading = np.float32((heading + turn_rate * self.dt) % (2 * np.pi))
        return end, heading, self._segment_hits_obstacle(start, end, obstacles)

    def advance_pollution(self, position, sources, velocity, previous, dose):
        """更新污染源，返回新位置、相对轨迹点、瞬时风险和累积剂量。"""
        sources = sources + velocity * self.dt
        relative = position[..., None, :] - sources
        current = self._pollution_probability(relative)
        return sources, relative, current, self.integrate_dose(dose, previous, current)

    def integrate_dose(self, dose, previous, current):
        return dose + 0.5 * (previous + current) * self.dt

    def calc_p_t(self, pollution_pos: np.ndarray) -> float:
        return float(self._pollution_probability(self._uav_pos - pollution_pos))

    def _pollution_probability(self, relative):
        r2 = np.einsum("...i,...i->...", relative, relative)
        pt = np.where(r2 <= self.pollution_det_r ** 2, 1 / (1 + (self.c2 * r2 ** 2 / self.c3) ** self.c1), 0)
        return 1 - (1 - pt).prod(axis=-1)

    # 污染源 设置，包括位置、速度、数量
    def _reset_pollution_state(self):
        # 数量
        minimum, maximum = self.pollution_num_range
        self.pollution_num = minimum if minimum == maximum else int(self.np_random.integers(minimum, maximum + 1))
        # 位置
        self._pollution_pos = self._generate_point_positions(self.pollution_spawn_bounds, self.pollution_num, self.pollution_dist_min)
        # 速度
        self.pollution_move_indices = self.np_random.choice(self.pollution_num, self.pollution_moving_num, replace=False)
        self.pollution_speed = np.zeros(self.pollution_num)
        self.pollution_speed[self.pollution_move_indices] = self.moving_source_speed
        self.pollution_dir = self.np_random.uniform(0.0, 2 * np.pi, self.pollution_num)
        self._pollution_vel = self.pollution_speed[:, None] * np.column_stack((np.cos(self.pollution_dir), np.sin(self.pollution_dir)))

    # 障碍物 设置，包括位置
    def _reset_obstacle_state(self):
        self._obstacle_pos = self._generate_point_positions(
            self.obstacle_spawn_bounds, self.obstacle_num, self.obstacle_dist_min,
        )

    def _segment_hits_obstacle(self, start, end, obstacles):
        """检测整段航迹。零长度线段的投影为零，退化为起点检测。"""
        segment = end - start
        offsets = obstacles - start[..., None, :]
        length_sq = np.einsum("...i,...i->...", segment, segment)[..., None]
        fractions = np.einsum("...ki,...i->...k", offsets, segment)
        np.divide(fractions, length_sq, out=fractions, where=length_sq > 0)
        offsets -= fractions.clip(0, 1)[..., None] * segment[..., None, :]
        distance_sq = np.einsum("...i,...i->...", offsets, offsets)
        return (distance_sq <= self.obstacle_radius ** 2).any(axis=-1)

    def _generate_point_positions(self, bounds, n_points, dist_min):
        """批量预取候选点，按原抽样顺序和最小间距筛选，最后按横坐标排序。"""
        lower, upper = bounds[:, 0], bounds[:, 1]
        points = np.empty((n_points, 2))
        if n_points == 0:
            return points
        rng = self.np_random
        # 第一个点必定接受。后续的任一点在 1000 次内无法放置时，按原规则整组重试。
        for _ in range(10000):
            points[0] = rng.uniform(lower, upper)
            index, tried = 1, 0
            while index < n_points:
                state = rng.bit_generator.state
                candidates = rng.uniform(lower, upper, size=(64 if tried == 0 else 256, 2))
                used = 0
                while used < len(candidates):
                    stop = min(len(candidates), used + 1000 - tried)
                    diff = candidates[used:stop, None] - points[:index]
                    dist2 = np.einsum("ijk,ijk->ij", diff, diff)
                    valid = np.flatnonzero((dist2 > dist_min ** 2).all(axis=1))
                    if valid.size:
                        used += int(valid[0]) + 1
                        points[index] = candidates[used - 1]
                        index += 1
                        tried = 0
                    else:
                        tried += stop - used
                        used = stop
                    if index == n_points or tried == 1000:
                        # 只消费真正使用过的点，保持与单局环境相同的种子序列。
                        rng.bit_generator.state = state
                        rng.random((used, 2))
                        break
                if tried == 1000:
                    break
            if index == n_points:
                return points[np.argsort(points[:, 0])]
        raise RuntimeError("Failed to place points with the given constraints.")
