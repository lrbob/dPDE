"""
run_ablation.py是一个新增的文件，这里面所有的代码都是新增代码
"""
import yaml
import argparse
from generate_pde import generate_darcy, generate_ns_nonbounded, generate_ns_bounded


def main():
    parser = argparse.ArgumentParser(description="Run ablation experiment")
    parser.add_argument('--config', required=True)
    parser.add_argument('--multiscale', action='store_true', help='enable multi-scale loss')
    parser.add_argument('--freq', action='store_true', help='enable frequency loss')
    parser.add_argument('--wandb', action='store_true', help='log metrics to wandb')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    config.setdefault('generate', {})
    config['generate']['enable_multiscale'] = args.multiscale
    config['generate']['enable_freq'] = args.freq
    config['generate']['use_wandb'] = args.wandb

    name = config['data']['name']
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