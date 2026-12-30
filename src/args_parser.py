import argparse
import yaml
import os


class ArgsParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description='训练参数设置')
        self._set_default_arguments()
        self.args = None

    def _set_default_arguments(self):
        self.parser.add_argument('--seed', type=int, default=0, help='种子')
        self.parser.add_argument('--device', type=str, default='cpu', help='代码运行设备')

        # 智能体设置
        self.parser.add_argument('--learning_rate', type=float, default=3e-4, help='学习率')
        self.parser.add_argument('--batch_size', type=int, default=256, help='批次大小')
        self.parser.add_argument('--gamma', type=float, default=0.99, help='回报折扣')
        self.parser.add_argument('--target_entropy', type=float, default=-2, help='目标熵（动作维度为 2）')

    def get_args(self, config_path):
        self.args = self.parser.parse_args()  # 这里会同时读取命令行传入的参数

        if os.path.exists(config_path):
            print(f'使用配置文件：{config_path} 设置参数')
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            for key, value in config.items():
                setattr(self.args, key, value)  # 会覆盖命令行传入的参数💦💦💦
        else:
            print(f'不存在配置文件：{config_path}，使用命令行修改后的参数，若未修改则为默认参数')

    def save_args(self, file_path):
        with open(file_path, 'w') as f:
            for key, value in vars(self.args).items():
                f.write(f'{key:<20}:{str(value):^10}\n')
