"""实验：从自动非重叠发言重新聚类，输入不含人物数或参考音频。"""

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
from scipy.cluster.hierarchy import linkage, fcluster
from pyannote.audio import Pipeline


def exclusive_turns(segments, respect_boundaries):
    """合并同一发言的短静音；可保留原始换人边界，始终排除重叠区域。"""
    boundaries = sorted({v for s in segments for v in (s['start'], s['end'])})
    turns = []
    overlap_break = False
    previous_speaker = None
    for start, end in zip(boundaries, boundaries[1:]):
        active = {s['speaker'] for s in segments if s['start'] < end and s['end'] > start}
        if len(active) != 1:
            overlap_break = overlap_break or len(active) > 1
            continue
        current_speaker = next(iter(active))
        same_turn = not respect_boundaries or current_speaker == previous_speaker
        if turns and not overlap_break and same_turn and start - turns[-1]['end'] < 0.4:
            turns[-1]['end'] = end
        else:
            turns.append({'start': start, 'end': end})
        overlap_break = False
        previous_speaker = current_speaker
    return turns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--diarization', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--classify-short-turns', action='store_true')
    parser.add_argument('--respect-turn-boundaries', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    original = json.loads((Path(args.diarization) / 'diarization.json').read_text())
    wave, rate = sf.read(args.audio, dtype='float32')
    if rate != 16000 or wave.ndim != 1:
        raise ValueError('Expected mono 16 kHz audio')
    segments = original['segments']
    boundaries = sorted({v for s in segments for v in (s['start'], s['end'])})
    turns = exclusive_turns(segments, args.respect_turn_boundaries)
    anchors = [t for t in turns if t['end'] - t['start'] >= 0.8]
    if not anchors:
        raise ValueError('没有足够长的非重叠发言，不能重新聚类')
    torch.set_num_threads(2)
    pipeline = _om.guarded_hf_call(Pipeline.from_pretrained, root / 'models/community-1').to(torch.device('cpu'))
    vectors = []
    for turn in anchors:
        clip = wave[max(0, round(turn['start'] * rate)):round(turn['end'] * rate)]
        with torch.inference_mode():
            vector = np.asarray(pipeline._embedding(torch.from_numpy(clip)[None, None]))[0]
        if not np.isfinite(vector).all():
            raise ValueError('非有限声纹')
        vectors.append(vector / max(np.linalg.norm(vector), 1e-12))
    vectors = np.stack(vectors)
    labels = (fcluster(linkage(vectors, method='average', metric='cosine'), 0.6, criterion='distance') - 1) if len(vectors) > 1 else np.zeros(1, dtype=int)
    identities = [f'SPEAKER_{i:02d}' for i in range(int(labels.max()) + 1)]
    centroids = np.stack([vectors[labels == i].mean(0) for i in range(len(identities))])
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)
    assignments = [{**t, 'speaker': identities[int(i)]} for t, i in zip(anchors, labels)]
    short_decisions = []
    if args.classify_short_turns:
        for turn in turns:
            if turn in anchors:
                continue
            clip = wave[max(0, round(turn['start'] * rate)):round(turn['end'] * rate)]
            decision = {**turn, 'speaker': None, 'accepted': False}
            if len(clip) >= max(round(0.3 * rate), pipeline._embedding.min_num_samples):
                with torch.inference_mode():
                    vector = np.asarray(pipeline._embedding(torch.from_numpy(clip)[None, None]))[0]
                if np.isfinite(vector).all():
                    scores = centroids @ (vector / max(np.linalg.norm(vector), 1e-12))
                    best = int(scores.argmax())
                    margin = float(scores[best] - np.delete(scores, best).max()) if len(scores) > 1 else 1.0
                    accepted = float(scores[best]) >= 0.4 and margin >= 0.05
                    decision.update(cosine=float(scores[best]), margin=margin, accepted=accepted,
                                    speaker=identities[best] if accepted else None)
            assignments.append({**turn, 'speaker': decision['speaker']})
            short_decisions.append(decision)
    # 只有自动独立发言用于创建身份；旧标签仅用于无独立段区域的诊断性回退。
    mapping = {}
    for old in original['speaker_ids']:
        support = np.zeros(len(identities))
        for turn, label in zip(anchors, labels):
            support[label] += sum(max(0, min(turn['end'], s['end']) - max(turn['start'], s['start'])) for s in segments if s['speaker'] == old)
        mapping[old] = identities[int(support.argmax())] if support.max() > 0 else None
    result = []
    for segment in segments:
        cuts = sorted({segment['start'], segment['end']} | {v for t in assignments for v in (t['start'], t['end']) if segment['start'] < v < segment['end']})
        for start, end in zip(cuts, cuts[1:]):
            mid = (start + end) / 2
            label = next((t['speaker'] for t in assignments if t['start'] <= mid < t['end']), mapping[segment['speaker']])
            if label is not None:
                result.append({'start': start, 'end': end, 'speaker': label})
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / 'speaker_embeddings.npy', centroids)
    # 条件直接复用自动发言区间，避免后续按旧碎片边界再次丢弃短句。
    condition_dir = output / 'internal_conditions'
    condition_dir.mkdir(exist_ok=True)
    conditions = []
    for index, identity in enumerate(identities):
        intervals = [t for t, label in zip(anchors, labels) if label == index]
        clip = np.concatenate([wave[round(t['start'] * rate):round(t['end'] * rate)] for t in intervals])
        sf.write(condition_dir / f'{identity}.wav', clip, rate, subtype='FLOAT')
        conditions.append({'speaker': identity, 'status': 'prepared_not_verified', 'file': f'{identity}.wav', 'intervals': intervals})
    (condition_dir / 'conditions.json').write_text(json.dumps({'purpose': 'internal same-input conditioning; not clone selection', 'conditions': conditions}, indent=2))
    report = {**original, 'backend': 'experimental exclusive-turn reclustering', 'speaker_ids': identities, 'segments': result, 'anchors': [{**t, 'speaker': identities[int(i)]} for t, i in zip(anchors, labels)], 'fallback_mapping': mapping, 'limitations': ['overlap labels use old-label support and are not verified', 'no exclusive speech identity discovery unsupported']}
    report['short_turn_decisions'] = short_decisions
    report['respect_turn_boundaries'] = args.respect_turn_boundaries
    report['original_overlap_intervals'] = [
        {'start': left, 'end': right} for left, right in zip(boundaries, boundaries[1:])
        if len({s['speaker'] for s in segments if s['start'] < right and s['end'] > left}) > 1
    ]
    (output / 'diarization.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ('speaker_ids', 'anchors', 'fallback_mapping')}))


if __name__ == '__main__':
    main()
