"""单输入实验入口：自动人数、人物归属、完整音轨；不代表音质已验收。"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np
import soundfile as sf
from background_routing import prepare_background


def write_report(path, report):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        while chunk := source.read(1024*1024):
            digest.update(chunk)
    return digest.hexdigest()


def is_exact_silence(path):
    if sf.info(path).frames == 0:
        raise ValueError('解码后音频为空')
    silent = True
    for block in sf.blocks(path, blocksize=65536, dtype='float32'):
        if not np.isfinite(block).all():
            raise ValueError('输入音频包含非有限数值')
        silent = silent and not np.any(block)
    return silent


def missing_conditions(conditions):
    entries = json.loads((conditions/'conditions.json').read_text(encoding='utf8'))['conditions']
    return len(entries), [item['speaker'] for item in entries if item['status'] != 'prepared_not_verified']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('--output', required=True)
    parser.add_argument('--experimental-refinement', action='store_true')
    parser.add_argument('--background', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = Path(args.input).resolve()
    output = Path(args.output).resolve()
    backend = os.environ.get('SPEAKER_SEPARATION_BACKEND', 'auto')
    if backend not in {'auto', 'sr_corrnet', 'multidecoder'}:
        parser.error('SPEAKER_SEPARATION_BACKEND 应为 auto、sr_corrnet 或 multidecoder')
    corrnet_assets = Path(os.environ.get('SPEAKER_CORRNET_ASSETS') or root/'models/corrnet').expanduser().resolve()
    corrnet_files = ('src_sr/sr_corrnet/__init__.py', 'sr_weights/config.yaml', 'sr_weights/model.pt')
    corrnet_python = root/'.background-venv'/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    corrnet_available = corrnet_python.is_file() and all((corrnet_assets/name).is_file() for name in corrnet_files)
    if backend == 'auto':
        backend = 'sr_corrnet' if corrnet_available else 'multidecoder'
    if backend == 'sr_corrnet' and not corrnet_available:
        parser.error('SR-CorrNet资源或隔离Python环境不完整，请检查 SPEAKER_CORRNET_ASSETS')
    if not source.is_file():
        parser.error('输入文件不存在')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('输出目录必须为空，避免混入旧音轨')
    interpreters = {name: root / name / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python') for name in ('.multi-venv', '.diar-venv')}
    for interpreter in interpreters.values():
        if not interpreter.is_file():
            parser.error(f'缺少隔离推理环境: {interpreter}')
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        parser.error('缺少 ffmpeg，无法统一读取音频/视频')
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output/'manifest.json'
    report = {'status': 'running', 'quality_status': 'not_accepted', 'source': str(source), 'source_sha256': file_sha256(source), 'stages': [], 'speaker_tracks': [], 'limitations': ['最多5路局部同时发声候选，未验证超出该上限的情况', '重叠分离采用8 kHz采样率，频率上限约4 kHz；写成16 kHz不会恢复高频', '完全没有独立发言的人物尚无可靠内部条件', '自然会话音质尚未验收']}
    report['separation'] = {'backend': backend}
    write_report(manifest_path, report)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYANNOTE_METRICS_ENABLED='0', HF_HUB_DISABLE_PROGRESS_BARS='1')
    normalized = output/'input.wav'; streams = output/'separation'; diar = output/'diarization'; conditions = output/'internal_conditions'; assigned = output/'assigned'; tracks = output/'tracks'
    audit_stage = ('audit_coverage', [str(interpreters['.multi-venv']), 'audit_track_coverage.py', '--original', str(normalized), '--tracks', str(tracks), '--output', str(output/'coverage')])
    diarization_evidence = []
    initial_separation = []
    if backend == 'multidecoder':
        initial_separation = [('separate', [str(interpreters['.multi-venv']), 'run_multidecoder_long.py', str(normalized), '--output', str(streams), '--save-windows'])]
        diarization_evidence = ['--count-evidence', str(streams/'result.json')]
    stages = [
        ('decode', [ffmpeg, '-nostdin', '-v', 'error', '-i', str(source), '-map', '0:a:0', '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_f32le', str(output/'original_input.wav')]),
        *initial_separation,
        ('diarize', [str(interpreters['.diar-venv']), 'run_diarization.py', str(normalized), '--output', str(diar), *diarization_evidence]),
        ('condition', [str(interpreters['.diar-venv']), 'prepare_tse_conditions.py', str(normalized), '--diarization', str(diar), '--output', str(conditions), '--aggregate']),
        ('attribute', [str(interpreters['.diar-venv']), 'attribute_separation_windows.py', '--streams', str(streams), '--diarization', str(diar), '--output', str(assigned), '--conditions', str(conditions), '--trim-embedding-silence', '--normalize-assigned-windows']),
        ('restore', [str(interpreters['.multi-venv']), 'restore_single_speaker_regions.py', str(normalized), '--diarization', str(diar), '--streams', str(streams), '--attributed', str(assigned), '--output', str(tracks)]),
        audit_stage,
    ]
    retry_diar = output/'identity_retry'
    retry_conditions = retry_diar/'internal_conditions'
    try:
        for stage_index, (name, command) in enumerate(stages):
            started = time.monotonic(); log_path = output/f'{name}.log'
            print('starting', name, flush=True)
            with log_path.open('w', encoding='utf8') as log:
                stage_environment = environment if name != 'separate_overlap' else {
                    key: value for key, value in environment.items() if key != 'CUDA_VISIBLE_DEVICES'
                }
                if name == 'separate_overlap' and 'CUDA_VISIBLE_DEVICES' in os.environ:
                    stage_environment['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES']
                process = subprocess.run(command, cwd=root, env=stage_environment, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
            report['stages'].append({'name': name, 'returncode': process.returncode, 'elapsed_seconds': time.monotonic()-started, 'log': str(log_path)})
            write_report(manifest_path, report)
            process.check_returncode()
            if name == 'separate_overlap':
                separation = json.loads((streams/'result.json').read_text(encoding='utf8'))
                report['separation'] = {key: value for key, value in separation.items() if key != 'windows'}
                write_report(manifest_path, report)
            if name == 'decode':
                print('starting background', flush=True)
                report['preprocessing'] = prepare_background(root, source, output/'original_input.wav', normalized,
                                                             background=args.background)
                if report['preprocessing']['status'] == 'degraded':
                    report['limitations'].append('本次音乐预处理不可用，已降级为原始音频说话人分离；详见preprocessing')
                write_report(manifest_path, report)
            if name in {'condition', 'condition_retry'} and (args.experimental_refinement or backend == 'sr_corrnet'):
                observed_count, missing = missing_conditions(conditions)
                if name == 'condition' and backend == 'sr_corrnet' and missing and observed_count > 1:
                    # 已检测到多个标签却缺少独立发言时，仅复核一次聚类，避免把短标签直接合并。
                    stages[stage_index+1:stage_index+1] = [
                        ('diarize_retry', [str(interpreters['.diar-venv']), 'run_diarization.py', str(normalized),
                            '--output', str(retry_diar), '--minimum-from-diarization', str(diar/'diarization.json')]),
                        ('condition_retry', [str(interpreters['.diar-venv']), 'prepare_tse_conditions.py', str(normalized),
                            '--diarization', str(retry_diar), '--output', str(retry_conditions), '--aggregate']),
                    ]
                    continue
                if name == 'condition_retry':
                    new_count, new_missing = missing_conditions(retry_conditions)
                    accepted = new_count == observed_count and len(new_missing) < len(missing)
                    report['identity_retry'] = {'accepted': accepted, 'observed_count': observed_count,
                                                'candidate_count': new_count, 'missing_before': len(missing),
                                                'missing_after': len(new_missing)}
                    if accepted:
                        diar, conditions, missing = retry_diar, retry_conditions, new_missing
                original_diar = diar
                refined_stages = []
                if missing:
                    diar = output/'refined_diarization'
                    conditions = diar/'internal_conditions'
                    refined_stages.append(('recluster', [str(interpreters['.diar-venv']), 'recluster_exclusive_turns.py', str(normalized), '--diarization', str(original_diar), '--output', str(diar), '--classify-short-turns', '--respect-turn-boundaries']))
                report['identity_strategy'] = {
                    'method': 'recluster_exclusive_turns' if missing else 'original_diarization',
                    'reason': 'missing_internal_conditions' if missing else 'all_internal_conditions_available',
                    'missing_speakers': missing,
                    'quality_verified': False,
                }
                streams = output/'refined_separation'
                if backend == 'sr_corrnet':
                    separation_stage = ('separate_overlap', [str(corrnet_python), 'separate_corrnet_windows.py', str(normalized),
                        '--output', str(streams), '--diarization', str(original_diar/'diarization.json'),
                        '--assets', str(corrnet_assets), '--device', os.environ.get('SPEAKER_CORRNET_DEVICE', 'auto')])
                    fallback = ['--condition-fallback', 'diarization']
                else:
                    separation_stage = ('refine_separation', [str(interpreters['.multi-venv']), 'run_multidecoder_long.py', str(normalized), '--output', str(streams), '--save-windows', '--diarization-count-evidence', str(original_diar/'diarization.json')])
                    fallback = []
                refined_stages.extend([
                    separation_stage,
                    ('attribute', [str(interpreters['.diar-venv']), 'attribute_separation_windows.py', '--streams', str(streams), '--diarization', str(diar), '--output', str(assigned), '--conditions', str(conditions), '--trim-embedding-silence', '--normalize-assigned-windows', '--attribution-block-seconds', '3', '--split-single-source-only', '--split-at-silence', '--cross-window-consensus', *fallback]),
                    ('restore', [str(interpreters['.multi-venv']), 'restore_single_speaker_regions.py', str(normalized), '--diarization', str(diar), '--streams', str(streams), '--attributed', str(assigned), '--output', str(output/'restored_tracks'), '--restore-policy', 'diarization', '--overlap-guard-seconds', '0.3', '--single-speaker-padding-seconds', '0', '--transition-fade-ms', '10']),
                    ('suppress_duplicates', [str(interpreters['.multi-venv']), 'suppress_duplicate_leakage.py', '--original', str(normalized), '--tracks', str(output/'restored_tracks'), '--diarization', str(diar), '--output', str(tracks)]),
                    audit_stage,
                ])
                # 仅根据本次自动条件决定后续阶段，不接收评分参考或样本类型。
                stages[stage_index+1:] = refined_stages
                write_report(manifest_path, report)
            no_speech_reason = None
            if name == 'decode' and is_exact_silence(normalized):
                no_speech_reason = 'decoded waveform is exactly zero'
            elif name == 'diarize' and not json.loads((diar/'diarization.json').read_text())['speaker_ids']:
                no_speech_reason = 'diarization detected no speakers'
            if no_speech_reason:
                tracks.mkdir(exist_ok=True)
                shutil.copyfile(normalized, tracks/'residual.wav')
                info = sf.info(normalized)
                report.update(status='no_speech_detected', reason=no_speech_reason, sample_rate=16000, seconds=info.duration, residual=str(tracks/'residual.wav'))
                write_report(manifest_path, report)
                print(json.dumps(report, ensure_ascii=False), flush=True)
                return
        expected = sf.info(normalized)
        identities = json.loads((diar/'diarization.json').read_text())['speaker_ids']
        actual = sorted(tracks.glob('SPEAKER_*.wav'))
        if {p.stem for p in actual} != set(identities):
            raise ValueError('人物表与输出音轨不一致')
        for path in actual:
            info = sf.info(path)
            if info.frames != expected.frames or info.samplerate != 16000:
                raise ValueError('输出时轴或采样率不一致')
            report['speaker_tracks'].append({'speaker': path.stem, 'file': str(path), 'samples': info.frames, 'silent': bool(is_exact_silence(path))})
        report.update(status='completed_unverified', sample_rate=16000, seconds=expected.duration, residual=str(tracks/'residual.wav'), diarization=str(diar/'diarization.json'))
        coverage = json.loads((output/'coverage/coverage.json').read_text(encoding='utf8'))
        report['coverage'] = coverage
        report['requires_review'] = bool(coverage['intervals'])
        report['unresolved_audio'] = None
        if report['requires_review']:
            report['quality_status'] = 'needs_review'
            report['unresolved_audio'] = {'file': coverage['unresolved_file'], 'samples': expected.frames,
                                          'sample_rate': expected.samplerate, 'kind': 'unresolved_not_a_speaker'}
            report['limitations'].append('部分声音未被人物轨充分保留，已单独输出待归属音轨，不能自动作为克隆素材')
        report['quality_failures'] = [item['speaker'] for item in report['speaker_tracks'] if item['silent']]
        if report['quality_failures']:
            report.update(status='completed_with_quality_failures', quality_status='failed_structural_audio_check')
        write_report(manifest_path, report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    except Exception as error:
        report.update(status='failed', error_type=type(error).__name__)
        write_report(manifest_path, report)
        raise


if __name__ == '__main__':
    main()
