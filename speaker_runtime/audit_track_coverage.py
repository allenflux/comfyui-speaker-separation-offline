"""检查局部波形缺失，独立保留待归属声音；不将其冒充某个人物或纯语音。"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def audit_coverage(original, tracks, sample_rate):
    original = np.asarray(original, dtype='float64')
    tracks = np.asarray(tracks, dtype='float64')
    if original.ndim != 1 or tracks.ndim != 2 or tracks.shape[1] != len(original) or not len(original):
        raise ValueError('覆盖检查需要等长非空单声道音轨')
    if sample_rate <= 0 or not np.isfinite(original).all() or not np.isfinite(tracks).all():
        raise ValueError('覆盖检查输入无效')
    reconstructed = tracks.sum(axis=0)
    residual = original-reconstructed
    frame_size = max(1, round(sample_rate*0.02))
    padding = (-len(original)) % frame_size
    x = np.pad(original, (0, padding)).reshape(-1, frame_size)
    r = np.pad(residual, (0, padding)).reshape(-1, frame_size)
    reconstructed_frames = x-r
    energy = np.mean(x*x, axis=1)
    residual_energy = np.mean(r*r, axis=1)
    cross = np.mean(r*x, axis=1)
    rms = np.sqrt(energy)
    threshold = max(10**(-55/20), float(np.percentile(rms, 95))*0.03)
    relative_residual = np.sqrt(residual_energy/np.maximum(energy, 1e-15))
    missing_projection = cross/np.maximum(energy, 1e-15)
    retained_energy = np.mean(reconstructed_frames**2, axis=1)/np.maximum(energy, 1e-15)
    # 排除静音、轻微带宽差异，以及重复增益造成的反相残差；不直接推断这是语音。
    # 独立检查超过约3dB的能量损失，避免整体变小但残差不足50%时漏报。
    suspicious = (rms >= threshold) & ((relative_residual >= 0.5) | (retained_energy <= 0.5)) & (missing_projection >= 0.15)
    edges = np.diff(np.r_[False, suspicious, False].astype(int))
    groups = []
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if groups and left-groups[-1][1] <= 3:
            groups[-1][1] = int(right)
        else:
            groups.append([int(left), int(right)])
    review = np.zeros(len(original), dtype='float64')
    intervals = []
    for left, right in groups:
        if int(suspicious[left:right].sum()) < 4:
            continue
        start = max(0, left*frame_size-round(sample_rate*0.02))
        end = min(len(original), right*frame_size+round(sample_rate*0.02))
        fade = min(round(sample_rate*0.01), (end-start)//2)
        weights = np.ones(end-start)
        if fade:
            weights[:fade] = np.linspace(0, 1, fade)
            weights[-fade:] = np.linspace(1, 0, fade)
        review[start:end] = np.maximum(review[start:end], weights)
        intervals.append({'start': start/sample_rate, 'end': end/sample_rate,
                          'max_relative_residual': float(relative_residual[left:right].max()),
                          'reason': 'unrepresented_waveform_requires_review'})
    unassigned = (residual*review).astype('float32')
    report = {'status': 'needs_review' if intervals else 'no_large_coverage_gap_detected',
              'kind': 'waveform_coverage_not_speech_or_identity_validation',
              'intervals': intervals, 'unresolved_seconds': float(np.count_nonzero(review)/sample_rate),
              'thresholds': {'frame_ms': 20, 'relative_residual': 0.5, 'missing_projection': 0.15,
                             'minimum_retained_energy': 0.5, 'minimum_flagged_ms': 80, 'rms_floor_dbfs': -55},
              'limitations': ['待归属声音可能含噪声或模型误差，不作为人物轨或克隆素材自动交付',
                              '此检查不证明人物身份正确，也不能发现所有音质问题']}
    return unassigned, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', required=True)
    parser.add_argument('--tracks', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    original, rate = sf.read(args.original, dtype='float32')
    paths = sorted(Path(args.tracks).glob('SPEAKER_*.wav'))
    tracks = []
    for path in paths:
        wave, track_rate = sf.read(path, dtype='float32')
        if track_rate != rate or wave.shape != original.shape:
            raise ValueError('人物轨与输入时轴不一致')
        tracks.append(wave)
    tracks = np.stack(tracks) if tracks else np.zeros((0, len(original)), dtype='float32')
    unresolved, report = audit_coverage(original, tracks, rate)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report.update(source_sha256=hashlib.sha256(Path(args.original).read_bytes()).hexdigest(),
                  samples=len(original), sample_rate=rate, unresolved_file=None)
    if report['intervals']:
        path = output/'unresolved_audio.wav'
        sf.write(path, unresolved, rate, subtype='FLOAT')
        report['unresolved_file'] = str(path.resolve())
    (output/'coverage.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({'status': report['status'], 'intervals': len(report['intervals'])}), flush=True)


if __name__ == '__main__':
    main()
