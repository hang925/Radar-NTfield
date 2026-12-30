import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.new_radar_differential import RadarEnvForTrainChild


class DifferentialEnvTest(unittest.TestCase):
    def setUp(self):
        self.env = RadarEnvForTrainChild()

    def _prepare(self, position, psi=0.0):
        """设置静止且远离雷达的确定状态。"""
        self.env.reset(seed=0)
        self.env.uav_pos = np.asarray(position, dtype=float)
        self.env.uav_psi = float(psi)
        self.env.uav_vel = 0.0
        self.env.uav_omega = 0.0
        self.env.t_num = 0
        self.env.p_r = 0.0
        self.env.path_length = 0.0
        self.env.radar_pos = [np.array([10.0, 140.0])]
        self.env.radar_num = 1
        self.env.update_pt()

    def test_spaces_and_no_wheel_state(self):
        self.assertEqual(self.env.action_space.shape, (2,))
        self.assertEqual(self.env.observation_space.shape, (17,))
        np.testing.assert_allclose(self.env.action_space.low, [-5.0, -np.pi / 4])
        np.testing.assert_allclose(self.env.action_space.high, [15.0, np.pi / 4])
        np.testing.assert_allclose(
            self.env.observation_space.low[:7],
            [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(self.env.observation_space.low[7:], -1.0)
        self.assertAlmostEqual(self.env.uav_long_accel_max, 4.0)
        self.assertAlmostEqual(self.env.uav_total_accel_max, 4.0)
        self.assertAlmostEqual(self.env.uav_omega_accel_max, 3.0)
        self.assertFalse(hasattr(self.env, 'wheel_radius'))
        self.assertFalse(hasattr(self.env, 'wheel_omega_left'))

    def test_reset_observation_belongs_to_observation_space(self):
        observation, info = self.env.reset(seed=7)
        self.assertEqual(info, {})
        self.assertEqual(observation.shape, (17,))
        self.assertTrue(self.env.observation_space.contains(observation))

    def test_reset_is_reproducible(self):
        observation_a, _ = self.env.reset(seed=123)
        position_a, psi_a = self.env.uav_pos.copy(), self.env.uav_psi
        observation_b, _ = self.env.reset(seed=123)
        np.testing.assert_array_equal(observation_a, observation_b)
        np.testing.assert_array_equal(position_a, self.env.uav_pos)
        self.assertEqual(psi_a, self.env.uav_psi)

    def test_invalid_action_shapes_are_rejected(self):
        self.env.reset(seed=1)
        with self.assertRaises(ValueError):
            self.env.step(np.array([1.0]))
        with self.assertRaises(ValueError):
            self.env.step(np.array([1.0, 0.0, 0.0]))
        with self.assertRaises(ValueError):
            self.env.step(np.array([np.nan, 0.0]))

    def test_first_step_respects_longitudinal_limit_and_command_clipping(self):
        self._prepare([20.0, 30.0], psi=0.3)
        old_psi = self.env.uav_psi

        _, _, terminated, _, info = self.env.step(np.array([100.0, 0.0]))

        expected_v = self.env.uav_long_accel_max * self.env.dt
        self.assertAlmostEqual(self.env.uav_vel, expected_v)
        self.assertAlmostEqual(self.env.uav_omega, 0.0)
        np.testing.assert_allclose(
            self.env.uav_pos,
            [20.0 + expected_v * np.cos(old_psi) * 0.1,
             30.0 + expected_v * np.sin(old_psi) * 0.1],
            atol=1e-6)
        self.assertAlmostEqual(self.env.uav_psi, old_psi)
        self.assertAlmostEqual(info['v_cmd'], 15.0)
        self.assertAlmostEqual(info['omega_cmd'], 0.0)
        self.assertAlmostEqual(info['linear_acceleration'], 4.0)
        self.assertAlmostEqual(info['centripetal_acceleration'], 0.0)
        self.assertAlmostEqual(info['total_acceleration'], 4.0)
        self.assertAlmostEqual(info['angular_acceleration'], 0.0)
        self.assertAlmostEqual(info['acceleration_scale'], 1.0)
        self.assertFalse(terminated)

    def test_linear_and_angular_acceleration_limits_over_repeated_commands(self):
        self._prepare([20.0, 20.0])
        for _ in range(12):
            v_previous = self.env.uav_vel
            omega_previous = self.env.uav_omega
            _, _, terminated, _, info = self.env.step(
                np.array([15.0, np.pi / 4]))
            self.assertLessEqual(
                abs(self.env.uav_vel - v_previous),
                self.env.uav_long_accel_max * self.env.dt + 1e-9)
            self.assertLessEqual(
                abs(self.env.uav_omega - omega_previous),
                self.env.uav_omega_accel_max * self.env.dt + 1e-9)
            self.assertLessEqual(
                info['total_acceleration'],
                self.env.uav_total_accel_max + 1e-9)
            self.assertAlmostEqual(
                info['total_acceleration'],
                np.hypot(info['linear_acceleration'],
                         info['centripetal_acceleration']),
                places=9)
            self.assertFalse(terminated)

    def test_total_acceleration_limits_steady_turn(self):
        self._prepare([50.0, 20.0])
        self.env.uav_vel = 6.0
        self.env.uav_omega = 0.4
        self.assertLessEqual(self.env.uav_vel * self.env.uav_omega,
                             self.env.uav_total_accel_max)

        _, _, terminated, _, info = self.env.step(
            np.array([self.env.uav_vel, np.pi / 4]))

        # 速度不变时，纯转向的向心加速度上限给出 omega <= 4 / 6。
        self.assertAlmostEqual(self.env.uav_vel, 6.0)
        self.assertAlmostEqual(self.env.uav_omega, 4.0 / 6.0, places=6)
        self.assertAlmostEqual(info['total_acceleration'], 4.0, places=5)
        self.assertLess(info['acceleration_scale'], 1.0)
        self.assertLessEqual(abs(info['angular_acceleration']),
                             self.env.uav_omega_accel_max + 1e-9)
        self.assertTrue(self.env.observation_space.contains(
            self.env.cal_states()))
        self.assertFalse(terminated)

    def test_total_acceleration_shares_budget_between_changes(self):
        self._prepare([50.0, 20.0])
        self.env.uav_vel = 5.0
        self.env.uav_omega = 0.0

        _, _, _, _, info = self.env.step(np.array([7.0, np.pi / 4]))

        self.assertGreater(self.env.uav_vel, 5.0)
        self.assertLess(self.env.uav_vel, 5.0 + 4.0 * self.env.dt)
        self.assertGreater(self.env.uav_omega, 0.0)
        self.assertLess(self.env.uav_omega, 0.3)
        self.assertLessEqual(info['total_acceleration'],
                             self.env.uav_total_accel_max + 1e-9)
        self.assertLess(info['acceleration_scale'], 1.0)
        self.assertLessEqual(abs(info['linear_acceleration']),
                             self.env.uav_long_accel_max + 1e-9)
        self.assertLessEqual(abs(info['angular_acceleration']),
                             self.env.uav_omega_accel_max + 1e-9)

    def test_zero_speed_turns_in_place_with_angular_acceleration_limit(self):
        self._prepare([50.0, 50.0], psi=0.01)
        position = self.env.uav_pos.copy()

        self.env.step(np.array([0.0, -np.pi / 4]))

        np.testing.assert_array_equal(self.env.uav_pos, position)
        self.assertAlmostEqual(self.env.uav_omega, -0.3)
        self.assertAlmostEqual(self.env.uav_vel, 0.0)
        self.assertGreaterEqual(self.env.uav_psi, 0.0)
        self.assertLess(self.env.uav_psi, 2 * np.pi)
        self.assertAlmostEqual(self.env.uav_psi, 0.01 - 0.3 * 0.1 + 2 * np.pi)

    def test_reward_includes_actual_path_length(self):
        self._prepare([20.0, 20.0])
        self.env.uav_vel = self.env.uav_vel_max
        d_now = np.linalg.norm(self.env.uav_pos - self.env.des_pos)

        _, reward, terminated, _, info = self.env.step(
            np.array([self.env.uav_vel_max, 0.0]))

        d_next = np.linalg.norm(self.env.uav_pos - self.env.des_pos)
        expected_reward = (
            -self.env.scale_delta_d * (d_next - d_now)
            -self.env.scale_time * self.env.dt
            -self.env.scale_path * abs(self.env.uav_vel) * self.env.dt
            -self.env.scale_detect_rate * self.env.pt)
        self.assertAlmostEqual(reward, expected_reward, places=6)
        self.assertAlmostEqual(info['path_length'], abs(self.env.uav_vel) * self.env.dt)
        self.assertFalse(terminated)

    def test_crossing_border_terminates_and_is_penalized(self):
        self._prepare([149.8, 10.0])
        self.env.uav_vel = self.env.uav_vel_max

        observation, reward, terminated, truncated, info = self.env.step(np.array([15.0, 0.0]))

        self.assertGreater(self.env.uav_pos[0], self.env.area_len)
        self.assertTrue(info['cross_border'])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info['reach'])
        self.assertLess(reward, -100.0)
        self.assertTrue(self.env.observation_space.contains(observation))

    def test_reaching_goal_terminates(self):
        self._prepare([140.0, 131.0], psi=np.pi / 2)

        _, reward, terminated, _, info = self.env.step(np.array([15.0, 0.0]))

        self.assertTrue(info['reach'])
        self.assertTrue(terminated)
        self.assertGreater(reward, 150.0)

    def test_timeout_terminates(self):
        self._prepare([20.0, 20.0])
        self.env.t_num = int(self.env.t_thresh)

        _, _, terminated, _, info = self.env.step(np.array([0.0, 0.0]))

        self.assertTrue(info['timeout'])
        self.assertTrue(terminated)

    def test_child_configuration_reaches_observation(self):
        env = (RadarEnvForTrainChild()
               .set_radar_num(5)
               .set_radar_range(18)
               .set_p_thresh(0.9))
        observation, _ = env.reset(seed=8)

        self.assertEqual(env.radar_num, 5)
        self.assertEqual(env.radar_range, 18)
        self.assertAlmostEqual(env.pr_thresh, -np.log(0.1))
        self.assertEqual(observation.shape, (17,))
        self.assertTrue(env.observation_space.contains(observation))


if __name__ == '__main__':
    unittest.main()
