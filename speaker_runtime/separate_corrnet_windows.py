"""按人物时间表处理重叠窗，向现有归属阶段提供独立分离窗。"""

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
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from mixture_gain import fit_mixture_gain
from prepare_corrnet_assets import verify_weights


SAMPLE_RATE = 16000
WINDOW_SAMPLES = 6*SAMPLE_RATE
HOP_SAMPLES = 3*SAMPLE_RATE
MIN_OVERLAP_SAMPLES = round(0.2*SAMPLE_RATE)


def overlap_intervals(segments, samples):
    """统计不同人物同时发声的区间，每个人物的重叠标注只计算一次。"""
    changes = defaultdict(Counter)
    for segment in segments:
        start = max(0, round(segment['start']*SAMPLE_RATE))
        end = min(samples, round(segment['end']*SAMPLE_RATE))
        if start < end:
            changes[start][segment['speaker']] += 1
            changes[end][segment['speaker']] -= 1
    active = Counter()
    previous = 0
    intervals = []
    for boundary, deltas in sorted(changes.items()):
        if len(active) > 1:
            if intervals and intervals[-1][1] == previous:
                intervals[-1] = (intervals[-1][0], boundary)
            else:
                intervals.append((previous, boundary))
        for person, delta in deltas.items():
            active[person] += delta
            if active[person] == 0:
                del active[person]
        previous = boundary
    return intervals


def load_separator(assets, device):
    from torch import cuda

    config = assets/'sr_weights/config.yaml'
    weights = assets/'sr_weights/model.pt'
    verify_weights(assets)
    sys.path.insert(0, str(assets/'src_sr'))
    from sr_corrnet import SSInference

    if device == 'auto':
        device = 'cuda:0' if cuda.is_available() else 'cpu'
    return _om.guarded_hf_call(SSInference.from_pretrained, config=str(config), checkpoint_path=str(weights), device=device), device


def run(audio, diarization, output, assets, device):
    samples, rate = sf.read(audio, dtype='float32')
    if rate != SAMPLE_RATE or samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError('SR-CorrNet输入应为16 kHz单声道且包含有效采样')
    windows = output/'windows'
    windows.mkdir(parents=True, exist_ok=False)
    diar = json.loads(diarization.read_text(encoding='utf8'))
    intervals = overlap_intervals(diar['segments'], len(samples))
    interval_index = 0
    model = None
    used_device = None
    decisions = []
    for start in range(0, len(samples), HOP_SAMPLES):
        end = min(start+WINDOW_SAMPLES, len(samples))
        clip = samples[start:end]
        while interval_index < len(intervals) and intervals[interval_index][1] <= start:
            interval_index += 1
        overlapping_samples = 0
        for left, right in intervals[interval_index:]:
            if left >= end:
                break
            overlapping_samples += max(0, min(end, right)-max(start, left))
        use_separator = overlapping_samples >= MIN_OVERLAP_SAMPLES and bool(np.any(clip))
        if use_separator:
            import torch

            if model is None:
                torch.set_num_threads(2)
                model, used_device = load_separator(assets, device)
            padded = np.pad(clip, (0, WINDOW_SAMPLES-len(clip)))
            wave = torch.from_numpy(resample_poly(padded, 1, 2))[None]
            with torch.inference_mode():
                result = model.process_waveform(wave)
            decoded = np.stack([track.cpu().numpy() for track in result['waveforms']])
            decoded = resample_poly(decoded, 2, 1, axis=-1)[:, :len(clip)]
            if decoded.shape[1] != len(clip) or not 1 <= len(decoded) <= 5 or not np.isfinite(decoded).all():
                raise ValueError('SR-CorrNet返回的分离轨数量、长度或数值无效')
            decoded, gains = fit_mixture_gain(decoded, clip)
        else:
            decoded, gains = clip[None, :], [1.0]
        count = len(decoded)
        decoded = resample_poly(decoded, 1, 2, axis=-1)
        padded = np.pad(decoded, ((0, 5-count), (0, 0)))
        np.savez_compressed(windows/f'{start//2:010d}.npz', audio=padded, start=start//2, sample_rate=8000)
        decisions.append({'start': start/rate, 'end': end/rate, 'predicted_count': count,
                          'used_corrnet': use_separator, 'mixture_fit_gains': gains})
    report = {'backend': 'sr_corrnet', 'seconds': len(samples)/rate, 'device': used_device,
              'total_windows': len(decisions), 'overlap_windows': sum(d['used_corrnet'] for d in decisions),
              'minimum_overlap_seconds': MIN_OVERLAP_SAMPLES/rate, 'windows': decisions}
    (output/'result.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('audio', type=Path)
    parser.add_argument('--diarization', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    run(args.audio, args.diarization, args.output, args.assets, args.device)
