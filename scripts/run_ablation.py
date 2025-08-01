"""
run_ablation.py是一个新增的文件，这里面所有的代码都是新增代码
"""
import yaml, argparse, os, sys
import argparse

# 将父目录加入 sys.path，保证 scripts 包可导入
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from scripts import generate_darcy, generate_ns_nonbounded, generate_ns_bounded

def main():
    parser = argparse.ArgumentParser(description="Run ablation experiment")
    parser.add_argument('--config', required=True)
    parser.add_argument('--multiscale', action='store_true', help='enable multi-scale loss')
    parser.add_argument('--freq', action='store_true', help='enable frequency loss')
    parser.add_argument('--wandb', action='store_true', help='log metrics to wandb')
    parser.add_argument('--arch', choices=['unet','pyramid'], default=None)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
# 原版代码：
    # config.setdefault('generate', {})
    # config['generate']['enable_multiscale'] = args.multiscale
    # config['generate']['enable_freq'] = args.freq
    # config['generate']['use_wandb'] = args.wandb

    # name = config['data']['name']
    gen_cfg = config.setdefault('generate', {})
    gen_cfg['enable_multiscale'] = args.multiscale
    gen_cfg['enable_freq'] = args.freq
    gen_cfg['use_wandb'] = args.wandb
    if args.arch is not None:
        gen_cfg['arch'] = args.arch

    name = config.get('data', {}).get('name')
    if name == 'Darcy':
        metrics = generate_darcy(config)
    elif name == 'NS-NonBounded':
        metrics = generate_ns_nonbounded(config)
    elif name == 'NS-Bounded':
        metrics = generate_ns_bounded(config)
    else:
        raise ValueError(f'Unsupported dataset {name}')
    print(metrics)


if __name__ == '__main__':
    main()