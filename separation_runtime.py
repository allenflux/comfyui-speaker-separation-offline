"""在独立Python环境运行多人分离，避免改变ComfyUI的模型依赖。"""
import json
import os
from pathlib import Path
import subprocess


def runtime_directory():
    configured = os.environ.get('SPEAKER_SEPARATION_RUNTIME')
    root = Path(configured).expanduser() if configured else Path(__file__).parent/'speaker_runtime'
    root = root.resolve()
    py_rel = 'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    python = root/'.multi-venv'/py_rel
    missing = []
    for vname in ('.multi-venv', '.diar-venv'):
        if not (root / vname / py_rel).is_file():
            missing.append(str(root / vname / py_rel))
    if not (root / 'run_automatic_pipeline.py').is_file():
        missing.append(str(root / 'run_automatic_pipeline.py'))
    models_dir = root / 'models'
    if not models_dir.is_dir():
        missing.append(f'{models_dir}（或设置环境变量 SPEAKER_CORRNET_ASSETS 并挂载模型目录）')
    if missing:
        raise RuntimeError(
            '[comfyui-speaker-separation] 缺少运行环境或本地模型目录（离线发布包已剔除 125MB Pod 虚拟环境与硬编码软链）：\n- '
            + '\n- '.join(missing)
            + '\n请设置环境变量 `SPEAKER_SEPARATION_RUNTIME` 指向已初始化的运行目录，'
              '或运行 `python speaker_runtime/install_runtime.py --model-root <ComfyUI>/models/speaker-separation` 完成初始化后重试。'
        )
    return root, python


def run_separation(source, output, *, background=False):
    """只接受已有媒体文件和新的输出目录；失败保留日志，不交付半成品。"""
    root, python = runtime_directory()
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_file():
        raise ValueError(f'输入媒体不存在：{source}')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('分离输出目录必须为空')
    output.mkdir(parents=True, exist_ok=True)
    # 日志放在运行目录旁，保持底层入口要求的空目录。
    log_path = output.with_name(output.name+'.log')
    environment = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    command = [str(python), str(root/'run_automatic_pipeline.py'), str(source),
               '--output', str(output), '--experimental-refinement']
    if background:
        command.append('--background')
    with log_path.open('w', encoding='utf8') as log:
        process = subprocess.run(command, cwd=root, env=environment, stdout=log,
                                 stderr=subprocess.STDOUT, timeout=14400)
    manifest_path = output/'manifest.json'
    if process.returncode or not manifest_path.is_file():
        raise RuntimeError(f'说话人分离失败，请查看日志：{log_path}')
    report = json.loads(manifest_path.read_text(encoding='utf8'))
    if report.get('status') not in {'completed_unverified', 'no_speech_detected'}:
        raise RuntimeError(f'分离结果未通过完整性检查：{manifest_path}')
    identities = set()
    for item in report.get('speaker_tracks', []):
        path = Path(item['file']).resolve()
        if not path.is_relative_to(output) or not path.is_file():
            raise RuntimeError('分离结果包含不存在或越界的音轨路径')
        if item['speaker'] in identities or item.get('silent'):
            raise RuntimeError('分离结果包含重复人物或全静音人物轨')
        identities.add(item['speaker'])
    unresolved = report.get('unresolved_audio')
    if report.get('requires_review') and not unresolved:
        raise RuntimeError('覆盖检查需要复核，但未提供待归属声音')
    if unresolved:
        path = Path(unresolved['file']).resolve()
        if not path.is_relative_to(output) or not path.is_file() or unresolved.get('kind') != 'unresolved_not_a_speaker':
            raise RuntimeError('待归属音轨路径或类型无效')
    return report
