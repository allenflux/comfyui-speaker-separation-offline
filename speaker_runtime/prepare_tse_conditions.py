"""从输入自己的自动人物时间表建立内部提取条件，不接收外部参考声音。"""
from pathlib import Path
from math import gcd
import argparse
import hashlib
import json
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--diarization', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--aggregate', action='store_true')
    args = parser.parse_args()
    data = json.loads((Path(args.diarization) / 'diarization.json').read_text())
    wave, rate = sf.read(args.audio, dtype='float32', always_2d=True)
    wave = wave.mean(axis=1); divisor = gcd(rate, 16000)
    wave = resample_poly(wave, 16000 // divisor, rate // divisor)
    segments = data['segments']
    boundaries = sorted({float(s[key]) for s in segments for key in ('start', 'end')})
    exclusive = []
    for left, right in zip(boundaries, boundaries[1:]):
        middle = (left + right) / 2
        active = {s['speaker'] for s in segments if s['start'] <= middle < s['end']}
        if len(active) != 1:
            continue
        speaker = next(iter(active))
        if exclusive and exclusive[-1]['speaker'] == speaker and abs(exclusive[-1]['end'] - left) < 1e-6:
            exclusive[-1]['end'] = right
        else:
            exclusive.append({'speaker': speaker, 'start': left, 'end': right})
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    conditions = []
    for speaker in data['speaker_ids']:
        candidates = [s for s in exclusive if s['speaker'] == speaker and s['end'] - s['start'] >= (0.6 if args.aggregate else 1.2)]
        if not candidates:
            conditions.append({'speaker': speaker, 'status': 'no_exclusive_speech_found'})
            continue
        selected = sorted(candidates, key=lambda s: s['end'] - s['start'], reverse=True)
        if not args.aggregate:
            selected = selected[:1]
        pieces = []; intervals = []; remaining = (12 if args.aggregate else 6) * 16000
        for segment in selected:
            start = max(0, round((segment['start'] + 0.1) * 16000))
            end = min(len(wave), round((segment['end'] - 0.1) * 16000), start + remaining)
            if end <= start:
                break
            pieces.append(wave[start:end]); remaining -= end-start
            intervals.append({'start': start/16000, 'end': end/16000})
        clip = np.concatenate(pieces)
        if len(clip) < 16000 or not np.isfinite(clip).all():
            conditions.append({'speaker': speaker, 'status': 'invalid_condition'})
            continue
        path = output / f'{speaker}.wav'
        sf.write(path, clip, 16000, subtype='FLOAT')
        conditions.append({'speaker': speaker, 'status': 'prepared_not_verified', 'file': path.name, 'intervals': intervals, 'aggregate': args.aggregate})
    report = {'purpose': 'internal model conditioning, not clone material selection', 'source_sha256': hashlib.sha256(Path(args.audio).read_bytes()).hexdigest(), 'external_reference_supplied': False, 'conditions': conditions}
    (output / 'conditions.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
