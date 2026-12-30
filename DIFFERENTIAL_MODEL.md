# 加速度受限的雷达规避 RL 环境

本工程用于雷达探测规避和最短可行路径学习。SAC 直接输出车辆运动指令，
采用机器狗中层任务的平面运动近似，只建模速度、转向和加速度能力。

## 1. 强化学习接口

- 动作（车体坐标系下的期望指令）：
  `v_cmd in [-5, 15] m/s`，`omega_cmd in [-pi/4, pi/4] rad/s`。
- 观测（17 维）：相对目标位置 x/y、航向、实际线速度、实际角速度、
  瞬时探测率、归一化累积探测概率、最多 5 部雷达的相对方向。
- SAC 目标熵为 `-2`，对应二维连续动作。
- 状态中保留实际速度 `v` 和实际角速度 `omega`。

## 2. 速度和加速度约束

参数为：

```text
线速度范围     [-5, 15] m/s
角速度范围     [-pi/4, pi/4] rad/s
纵向加速度上限 4 m/s^2
总加速度上限   4 m/s^2
角加速度上限   3 rad/s^2
```

策略给出期望速度后，环境先施加纵向和角加速度限制：

```text
|v_next - v_previous| / dt     <= 4
|omega_next - omega_previous| / dt <= 3
```

车体平面加速度由切向加速度和向心加速度合成：

```text
a_tangential = (v_next - v_previous) / dt
a_centripetal = v_next * omega_next
a_total = sqrt(a_tangential^2 + a_centripetal^2)

a_total <= 4 m/s^2
```

同时请求强加减速和强转向，环境会在保证不超限的前提下，将相对上一状态的速度增量同比例缩小，使切向加速度和向心加速度共同使用总加速度预算。

## 3. 以最短可行路径为学习目标

环境在回报中加入实际行驶路径长度。单步中心轨迹长度和累计路径长度为：

```text
step_length = |v_actual| * dt
path_length += step_length
```

记当前到目标距离的变化为 `d_now - d_next`，则核心奖励为：

```text
r = 6 * (d_now - d_next)            # 接近目标的势能塑形
    + 200 * reach_flag              # 到达奖励
    - 0.5 * dt                      # 时间成本
    - 1.0 * |v_actual| * dt         # 实际路径长度成本
    - 200 * exposure_flag           # 暴露惩罚
    - 200 * cross_border_flag       # 越界惩罚
    - 0.1 * pt                      # 瞬时探测风险
```

只奖励净接近量，路径项惩罚每一米实际行驶距离，因此绕路、回头和无效绕圈会降低累计回报；
在满足不暴露、不越界、可到达等条件的前提下，策略会学习更短的路径。雷达暴露和越界仍然终止回合，构成“可行”的约束。

`info["path_length"]` 保存实际路径长度，`info["linear_acceleration"]`、
`info["centripetal_acceleration"]`、`info["total_acceleration"]`、
`info["angular_acceleration"]` 和 `info["acceleration_scale"]` 可用于检查约束
是否被总加速度上限缩放。

## 4. 训练与评估

```bash
python main_baselines3.py
python test_baselines3.py
python -m unittest tests.test_differential_env -v
```

