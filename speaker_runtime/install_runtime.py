"""在 ComfyUI 基础镜像中准备三个独立环境和共享模型入口。"""

# [comfyui-offline] 运行前内存预检与离线安全辅助加载
def _load_offline_mem_helper():
    import importlib.util as _iu, os as _os, sys as _sys
    _k = '_comfy_offline_mem_ca89e712fd'
    _m = _sys.modules.get(_k)
    if _m is None:
        _p = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '_offline_memory.py'))
        _sp = _iu.spec_from_file_location(_k, _p)
        _m = _iu.module_from_spec(_sp)
        _sys.modules[_k] = _m
        _sp.loader.exec_module(_m)
    return _m
_om = _load_offline_mem_helper()
import argparse
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import venv


ROOT = Path(__file__).resolve().parent
SHARED_PACKAGES = ('torch', 'torchaudio', 'torchvision', 'torchcodec', 'onnxruntime-gpu')
WORKERS = {
    'multi': 'import numpy, scipy, soundfile',
    'diar': 'from pyannote.audio import Pipeline',
    'background': (
        "from audio_separator.separator import Separator; import loguru, rotary_embedding_torch; "
        "import onnxruntime as ort; assert 'CPUExecutionProvider' in ort.get_available_providers()"
    ),
}


def shared_versions():
    versions = {}
    for package in SHARED_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            if package in {'torch', 'torchaudio', 'onnxruntime-gpu'}:
                raise RuntimeError(f'基础镜像缺少 {package}') from None
    return versions


def install_workers(runtime, constraints, base_versions):
    # 环境变量中的安装目标和用户配置不应改变虚拟环境的安装位置。
    environment = {key: value for key, value in os.environ.items() if not key.startswith('PIP_')}
    environment['PIP_CONFIG_FILE'] = os.devnull
    environment['PYTHONNOUSERSITE'] = '1'
    environment.pop('PYTHONPATH', None)
    executable = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    for name, import_check in WORKERS.items():
        directory = runtime/f'.{name}-venv'
        if directory.is_symlink() or (directory.exists() and not (directory/'pyvenv.cfg').is_file()):
            raise ValueError(f'运行环境目录冲突：{directory}')
        if not directory.exists():
            venv.EnvBuilder(with_pip=True, system_site_packages=True).create(directory)
        interpreter = directory/executable
        _om.skip_runtime_pip([str(interpreter), '-I', '-m', 'pip', 'install', '--no-cache-dir',
                        *constraints, '-r', str(ROOT/f'requirements-{name}.txt')],
                       env=environment, check=True)
        check_shared = (
            'from importlib.metadata import version\n'
            f'expected = {base_versions!r}\n'
            'assert all(version(name) == value for name, value in expected.items()), expected\n'
        )
        subprocess.run([str(interpreter), '-I', '-c', check_shared+import_check],
                       env=environment, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-root', type=Path, required=True, help='容器内共享模型目录')
    args = parser.parse_args()
    if not shutil.which('ffmpeg'):
        parser.error('基础镜像缺少 ffmpeg')
    target = args.model_root.resolve()
    if target == ROOT/'models':
        parser.error('共享模型目录必须在节点运行目录之外')
    model_link = ROOT/'models'
    if os.path.lexists(model_link) and (not model_link.is_symlink() or model_link.resolve() != target):
        parser.error(f'模型入口已存在：{model_link}')
    base_versions = shared_versions()
    with tempfile.TemporaryDirectory(prefix='speaker-install-') as work:
        pin_file = Path(work)/'shared-constraints.txt'
        pin_file.write_text(''.join(f'{name}=={value}\n' for name, value in base_versions.items()), encoding='utf8')
        constraints = ['-c', str(pin_file)]
        for constraint in shlex.split(os.environ.get('PIP_CONSTRAINT', '')):
            constraints.extend(['-c', constraint])
        install_workers(ROOT, constraints, base_versions)
    if not model_link.is_symlink():
        model_link.symlink_to(target, target_is_directory=True)


if __name__ == '__main__':
    main()
