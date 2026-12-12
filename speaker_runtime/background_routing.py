"""编排可降级的去伴奏子进程，不把模型依赖装入说话人环境。"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import signal
import time


def run_worker(command, root, log, timeout_seconds=3600):
    """超时终止整个预处理进程组，避免ffmpeg或模型子进程遗留。"""
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=root,
                               start_new_session=os.name != 'nt')
    try:
        returncode = process.wait(timeout=timeout_seconds)
    except BaseException:
        if process.poll() is None:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            else:
                os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=15)
        raise
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def prepare_background(root, original, decoded, destination, *, background=False):
    started = time.monotonic()
    directory = destination.parent
    report_path = directory/'background.json'
    python = root/'.background-venv'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    report = {'status': 'degraded', 'route': 'original', 'reason': 'background_environment_missing',
              'quality_verified': False}
    if python.is_file():
        try:
            with (directory/'background.log').open('w', encoding='utf8') as log:
                run_worker([str(python), str(root/'preprocess_background.py'),
                                '--original', str(original), '--normalized', str(decoded),
                                '--output', str(destination), '--assets', str(root/'models/background'),
                                '--report', str(report_path)] + (['--background'] if background else []), root, log)
            report = json.loads(report_path.read_text(encoding='utf8'))
            if not isinstance(report, dict) or report.get('status') not in {'completed', 'degraded'}:
                raise ValueError('无效的预处理状态')
            if report.get('route') not in {'original', 'mel_band_vocals'}:
                raise ValueError('无效的预处理路由')
            if report['route'] == 'mel_band_vocals' and not destination.is_file():
                raise ValueError('缺少去伴奏输出')
            if report['route'] == 'mel_band_vocals' and report['status'] != 'completed':
                raise ValueError('去伴奏未正常完成')
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            report = {'status': 'degraded', 'route': 'original', 'reason': str(error),
                      'error_type': type(error).__name__, 'quality_verified': False}
    if background and (report['status'] != 'completed' or not (directory/'background.wav').is_file()):
        raise RuntimeError('背景轨生成失败：' + str(report.get('reason', '缺少背景文件')))
    if report['route'] == 'original':
        shutil.copyfile(decoded, destination)
    report['original_decoded_file'] = str(decoded)
    report['processed_file'] = str(destination)
    report['elapsed_seconds'] = time.monotonic()-started
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    return report
