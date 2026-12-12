"""在独立分离窗口内认人，再按人物叠加；不以拼接槽位代表人物。"""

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
from pathlib import Path
import argparse
import json
import numpy as np
import soundfile as sf
import torch
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly
from pyannote.audio import Pipeline


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def trim_embedding_silence(wave):
    """只缩短声纹输入；分离音频和输出时轴不裁剪。输入为16 kHz。"""
    frame = 320
    padded = np.pad(wave, (0, (-len(wave)) % frame))
    rms = np.sqrt(np.mean(padded.reshape(-1, frame) ** 2, axis=1))
    active = np.flatnonzero(rms > max(1e-5, float(rms.max()) * 0.05))
    if not len(active):
        return wave
    start = max(0, int(active[0]) * frame - 1600)
    end = min(len(wave), (int(active[-1]) + 1) * frame + 1600)
    return wave[start:end] if end - start >= 8000 else wave


def silence_boundaries(wave):
    """在至少0.6秒的内部低能量间隙中点切分；不把头尾静音拆成片段。"""
    signal = wave.sum(axis=0)
    frame = 160
    padded = np.pad(signal, (0, (-len(signal)) % frame))
    rms = np.sqrt(np.mean(padded.reshape(-1, frame) ** 2, axis=1))
    active = rms > max(1e-5, float(rms.max()) * 0.02)
    edges = np.flatnonzero(np.diff(np.r_[False, ~active, False].astype(int)))
    cuts = [0]
    for left, right in edges.reshape(-1, 2):
        if right - left >= 30 and active[:left].any() and active[right:].any():
            cuts.append(int((left + right) // 2) * frame)
    return cuts + [wave.shape[1]]


def attribution_blocks(files, seconds, counts=None, split_at_silence=False):
    """只分割归属范围；沿用分离窗原有权重，避免分块后改变混合比例。"""
    for path in files:
        with np.load(path) as data:
            wave = data['audio']; start = int(data['start'])
        weight = np.maximum(np.sin(np.linspace(0, np.pi, 48000, dtype='float32')) ** 2, 1e-3)[:wave.shape[1]]
        size = 48000 if counts is not None and counts[start] > 1 else round(seconds * 8000)
        cuts = list(range(0, wave.shape[1], size)) + [wave.shape[1]]
        if split_at_silence and counts is not None and counts[start] == 1:
            cuts = silence_boundaries(wave)
        for offset, end in zip(cuts, cuts[1:]):
            yield wave[:, offset:end], start + offset, weight[offset:end], start


def reconcile_window_identities(candidates, tracks, assigned_weights):
    """实验：仅在共同区间波形高度一致时统一已接受身份，不补造拒绝源。"""
    boundaries = sorted({value for c in candidates for value in (c['start'], c['end'])})
    conflicts = []
    for left, right in zip(boundaries, boundaries[1:]):
        if right - left < 4000:
            continue
        active = [c for c in candidates if c['start'] <= left and c['end'] >= right]
        parents = list(range(len(active)))
        def find(i):
            while parents[i] != i:
                i = parents[i]
            return i
        for i, first in enumerate(active):
            x = first['audio'][left-first['start']:right-first['start']]
            for j in range(i + 1, len(active)):
                second = active[j]
                if first['window_start'] == second['window_start']:
                    continue
                y = second['audio'][left-second['start']:right-second['start']]
                denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
                if denominator > 1e-10 and float(np.dot(x, y)) / denominator >= 0.95:
                    parents[find(j)] = find(i)
        groups = {}
        for i, candidate in enumerate(active):
            groups.setdefault(find(i), []).append(candidate)
        for group in groups.values():
            if len({c['person'] for c in group}) < 2:
                continue
            # 不凭同窗泄漏建立关系，也不允许同窗两路通过传递关系合并。
            if len({c['window_start'] for c in group}) != len(group):
                continue
            winner = max(group, key=lambda c: c['score'])
            for candidate in group:
                if candidate['person'] == winner['person']:
                    continue
                region = slice(left-candidate['start'], right-candidate['start'])
                weight = candidate['weight'][region]
                contribution = candidate['audio'][region] * weight
                tracks[candidate['person'], left:right] -= contribution
                assigned_weights[candidate['person'], left:right] -= weight
                tracks[winner['person'], left:right] += contribution
                assigned_weights[winner['person'], left:right] += weight
            conflicts.append({'start': left/8000, 'end': right/8000, 'winner_index': winner['person'], 'candidate_indices': [c['person'] for c in group], 'basis': 'highest original embedding cosine; identity not independently verified'})
    assigned_weights[:] = np.maximum(assigned_weights, 0)
    tracks[assigned_weights < 1e-8] = 0
    return conflicts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--streams', required=True)
    parser.add_argument('--diarization', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--conditions')
    parser.add_argument('--trim-embedding-silence', action='store_true')
    parser.add_argument('--normalize-assigned-windows', action='store_true')
    parser.add_argument('--condition-fallback', choices=['error','diarization'], default='error')
    parser.add_argument('--attribution-block-seconds', type=float, choices=[3.0, 6.0], default=6.0)
    parser.add_argument('--split-single-source-only', action='store_true')
    parser.add_argument('--split-at-silence', action='store_true')
    parser.add_argument('--cross-window-consensus', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    source = Path(args.streams)
    meta = json.loads((source / 'result.json').read_text())
    output_samples = round(meta['seconds'] * 16000)
    # 16 kHz 奇数长度降采样会向上取整，升采样后须裁回原始时轴。
    samples = (output_samples + 1) // 2
    diar = Path(args.diarization)
    identities = json.loads((diar / 'diarization.json').read_text())['speaker_ids']
    centroids = normalize(np.load(diar / 'speaker_embeddings.npy'))
    torch.set_num_threads(2)
    pipeline = _om.guarded_hf_call(Pipeline.from_pretrained, root / 'models/community-1').to(torch.device('cpu'))
    centroid_origins = {identity:'diarization' for identity in identities}
    if args.conditions:
        condition_dir = Path(args.conditions)
        manifest = json.loads((condition_dir / 'conditions.json').read_text())
        conditions = {item['speaker']: item for item in manifest['conditions']}
        vectors = []
        for identity_index, identity in enumerate(identities):
            item = conditions[identity]
            if item['status'] != 'prepared_not_verified':
                if args.condition_fallback == 'diarization':
                    vectors.append(centroids[identity_index])
                    centroid_origins[identity] = 'diarization_fallback_missing_exclusive_speech'
                    continue
                raise ValueError(f'{identity} 没有可用自动条件，不能假装完成校准')
            clip, rate = sf.read(condition_dir / item['file'], dtype='float32')
            if rate != 16000:
                raise ValueError('Expected 16 kHz internal conditions')
            # 使条件声纹与8 kHz分离器的有效带宽一致。
            clip = resample_poly(resample_poly(clip, 1, 2), 2, 1)
            if args.trim_embedding_silence:
                clip = trim_embedding_silence(clip)
            with torch.inference_mode():
                vectors.append(np.asarray(pipeline._embedding(torch.from_numpy(clip)[None, None]))[0])
            centroid_origins[identity] = 'same_input_exclusive_speech'
        centroids = normalize(np.stack(vectors))
    tracks = np.zeros((len(identities), samples), dtype='float32')
    assigned_weights = np.zeros_like(tracks)
    rejected = np.zeros((5, samples), dtype='float32')
    weights = np.zeros(samples, dtype='float32')
    original_sum = np.zeros(samples, dtype='float32')
    decisions = []
    candidates = []
    files = sorted((source / 'windows').glob('*.npz'))
    if not files:
        raise ValueError('缺少独立分离窗口，请先启用 --save-windows')
    counts = {round(w['start'] * 8000): w['predicted_count'] for w in meta['windows']} if args.split_single_source_only else None
    for wave, start, weight, window_start in attribution_blocks(files, args.attribution_block_seconds, counts, args.split_at_silence):
        end = start + wave.shape[1]
        energy = np.mean(wave ** 2, axis=1)
        present = np.flatnonzero(energy > max(1e-10, float(energy.max()) * 0.0064))
        rows = []; assigned = set()
        if len(present) and len(identities):
            audio16 = resample_poly(wave[present], 2, 1, axis=1)
            with torch.inference_mode():
                if args.trim_embedding_silence:
                    vectors = normalize(np.stack([np.asarray(pipeline._embedding(torch.from_numpy(trim_embedding_silence(clip))[None, None]))[0] for clip in audio16]))
                else:
                    vectors = normalize(np.asarray(pipeline._embedding(torch.from_numpy(audio16)[:, None])))
            scores = np.nan_to_num(vectors @ centroids.T, nan=-1.0)
            row_ids, col_ids = linear_sum_assignment(-scores)
            for row, person in zip(row_ids, col_ids):
                stream = int(present[row]); score = float(scores[row, person])
                others = np.delete(scores[row], person)
                margin = score - float(others.max()) if len(others) else 1.0
                accepted = score >= 0.4 and margin >= 0.05
                rows.append({'stream': stream, 'speaker': identities[person], 'cosine': score, 'margin': margin, 'accepted': accepted})
                if accepted:
                    assigned.add(stream)
        # 与分离器的 6 秒窗权重一致，每个人物按同一时轴重建。
        for row in rows:
            if row['accepted']:
                person = identities.index(row['speaker'])
                tracks[person, start:end] += wave[row['stream']] * weight
                assigned_weights[person, start:end] += weight
                if args.cross_window_consensus:
                    candidates.append({'start': start, 'end': end, 'window_start': window_start, 'person': person, 'score': row['cosine'], 'audio': wave[row['stream']], 'weight': weight})
        for stream in range(len(wave)):
            if stream not in assigned:
                rejected[stream, start:end] += wave[stream] * weight
        original_sum[start:end] += wave.sum(axis=0) * weight
        weights[start:end] += weight
        decisions.append({'start': start / 8000, 'end': end / 8000, 'window_start': window_start / 8000, 'matches': rows})
    conflicts = reconcile_window_identities(candidates, tracks, assigned_weights) if args.cross_window_consensus else []
    divisor = np.maximum(weights, 1e-8)
    # 未归属窗口是未知观测，实验模式不把它当该人物静音来平均。
    tracks /= np.maximum(assigned_weights, 1e-8) if args.normalize_assigned_windows else divisor
    rejected /= divisor; original_sum /= divisor
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    for name, track in zip(identities, tracks):
        sf.write(output / f'{name}.wav', resample_poly(track, 2, 1)[:output_samples], 16000, subtype='FLOAT')
    for i, track in enumerate(rejected):
        sf.write(output / f'unassigned_slot_{i}.wav', resample_poly(track, 2, 1)[:output_samples], 16000, subtype='FLOAT')
    if args.normalize_assigned_windows:
        sf.write(output / 'reconstruction_residual.wav', resample_poly(original_sum-tracks.sum(0), 2, 1)[:output_samples], 16000, subtype='FLOAT')
    report = {'status': 'diagnostic_not_accepted', 'method': 'assign each window before overlap-add', 'conditions': args.conditions, 'centroid_origins': centroid_origins, 'trim_embedding_silence': args.trim_embedding_silence, 'normalize_assigned_windows': args.normalize_assigned_windows, 'speaker_ids': identities, 'seconds': samples / 8000, 'conservation_max_error': float(np.max(np.abs(tracks.sum(0) + rejected.sum(0) - original_sum))), 'decisions': decisions}
    report['attribution_block_seconds'] = args.attribution_block_seconds
    report['split_single_source_only'] = args.split_single_source_only
    report['split_at_silence'] = args.split_at_silence
    report['cross_window_consensus'] = args.cross_window_consensus
    report['identity_conflicts'] = conflicts
    (output / 'attribution.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'decisions'}))


if __name__ == '__main__':
    main()
