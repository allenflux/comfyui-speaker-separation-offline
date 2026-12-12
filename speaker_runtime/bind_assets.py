"""绑定同一主机上已验证的模型和隔离环境，不安装依赖或下载权重。"""
import argparse
import os
from pathlib import Path


def bind_assets(source, destination, check=False, with_background=False, with_corrnet=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError('资源来源不能是目标目录本身')
    required = ['models', '.multi-venv', '.diar-venv']
    executable = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    checks = ['models/community-1/config.yaml', f'.multi-venv/{executable}', f'.diar-venv/{executable}']
    if with_corrnet:
        checks.extend(['models/corrnet/src_sr/sr_corrnet/__init__.py',
                       'models/corrnet/sr_weights/config.yaml', 'models/corrnet/sr_weights/model.pt'])
    else:
        checks.append('models/multidecoder')
    if with_background or with_corrnet:
        required.append('.background-venv')
        checks.extend([f'.background-venv/{executable}', 'models/background/yamnet.onnx',
                       'models/background/yamnet_class_map.csv',
                       'models/background/LICENSE', 'models/background/vocals_mel_band_roformer.ckpt',
                       'models/background/vocals_mel_band_roformer.yaml'])
    for relative in checks:
        if not (source/relative).exists():
            raise ValueError(f'缺少已安装的资源：{source/relative}')
    # 先检查全部目标，避免已存在资源冲突时只绑定了一部分。
    for name in required:
        target = destination/name
        if os.path.lexists(target) and target.resolve() != (source/name).resolve():
            raise ValueError(f'不覆盖已有资源：{target}')
    if not check:
        destination.mkdir(parents=True, exist_ok=True)
        for name in required:
            target = destination/name
            if not os.path.lexists(target):
                target.symlink_to(source/name, target_is_directory=True)
    return {name: str(source/name) for name in required}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, help='同一主机上现有的已验证运行环境目录')
    parser.add_argument('--check', action='store_true', help='仅检查，不创建链接')
    parser.add_argument('--with-background', action='store_true', help='同时检查并绑定自动去伴奏环境')
    parser.add_argument('--with-corrnet', action='store_true', help='绑定SR-CorrNet及去伴奏环境，不要求旧分离权重')
    args = parser.parse_args()
    try:
        result = bind_assets(args.source, Path(__file__).parent, args.check, args.with_background, args.with_corrnet)
    except (ValueError, OSError) as error:
        parser.exit(1, f'{error}\n')
    for name, path in result.items():
        print(f'{name}: {path}')


if __name__ == '__main__':
    main()
