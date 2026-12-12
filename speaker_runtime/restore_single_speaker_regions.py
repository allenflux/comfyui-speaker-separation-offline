"""在时间表与局部分离人数均指向单人时，保留原音；重叠仍使用分离结果。"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from scipy.ndimage import maximum_filter1d
from math import gcd


def blend_restored_regions(tracks, wave, active, restore, fade_samples=0):
    """只在获准的单人区间内淡入淡出；不向重叠区延伸原音。"""
    owner = np.where(restore, active.argmax(axis=0) + 1, 0)
    edges = np.r_[0, np.flatnonzero(owner[1:] != owner[:-1]) + 1, len(owner)]
    result = tracks.copy()
    for start, end in zip(edges[:-1], edges[1:]):
        if owner[start] == 0:
            continue
        weight = np.ones(end-start, dtype='float32')
        fade = min(fade_samples, len(weight)//2)
        if fade:
            weight[:fade] = np.linspace(0, 1, fade)
            weight[-fade:] = np.linspace(1, 0, fade)
        result[:, start:end] *= 1-weight
        result[owner[start]-1, start:end] += wave[start:end]*weight
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--diarization', required=True)
    parser.add_argument('--streams', required=True)
    parser.add_argument('--attributed', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--restore-policy', choices=['window-consensus', 'diarization'], default='window-consensus')
    parser.add_argument('--overlap-guard-seconds', type=float, default=0)
    parser.add_argument('--single-speaker-padding-seconds', type=float, default=0.15)
    parser.add_argument('--transition-fade-ms', type=float, default=0)
    args = parser.parse_args()
    if not np.isfinite(args.transition_fade_ms) or args.transition_fade_ms < 0:
        parser.error('--transition-fade-ms 必须是非负有限数')
    diar = json.loads((Path(args.diarization)/'diarization.json').read_text())
    if diar['source_sha256'] != hashlib.sha256(Path(args.audio).read_bytes()).hexdigest():
        raise ValueError('时间表不属于本次输入')
    wave, rate = sf.read(args.audio, dtype='float32', always_2d=True)
    divisor = gcd(rate,16000); wave = resample_poly(wave.mean(1),16000//divisor,rate//divisor)
    files = sorted(Path(args.attributed).glob('SPEAKER_*.wav'))
    identities = [f.stem for f in files]
    tracks = np.stack([sf.read(f,dtype='float32')[0] for f in files])
    if tracks.shape[1] != len(wave):
        raise ValueError('时轴不一致')
    active = np.zeros_like(tracks,dtype=bool)
    for segment in diar['segments']:
        start = max(0,round((segment['start']-args.single_speaker_padding_seconds)*16000))
        end = min(len(wave),round((segment['end']+args.single_speaker_padding_seconds)*16000))
        active[identities.index(segment['speaker']),start:end] = True
    multiple = np.zeros(len(wave),dtype=bool)
    # 重聚类可能把原重叠标签映射为同一人；不得因此把混音当作单人原音恢复。
    for interval in diar.get('original_overlap_intervals', []):
        multiple[max(0,round(interval['start']*16000)):min(len(wave),round(interval['end']*16000))] = True
    if args.overlap_guard_seconds > 0:
        radius = round(args.overlap_guard_seconds * 16000)
        multiple = maximum_filter1d((multiple | (active.sum(0)>1)).astype('uint8'), size=2*radius+1, mode='constant').astype(bool)
    evidence = json.loads((Path(args.streams)/'result.json').read_text())
    covered = np.zeros(len(wave),dtype=bool)
    for window in evidence['windows']:
        interval=slice(round(window['start']*16000),round(window['end']*16000))
        covered[interval] = True
        if args.restore_policy == 'window-consensus' and window['predicted_count'] > 1:
            multiple[interval] = True
    restore = (active.sum(0)==1) & ~multiple & covered
    tracks = blend_restored_regions(tracks, wave, active, restore, round(args.transition_fade_ms*16))
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    for identity,track in zip(identities,tracks):
        sf.write(output/f'{identity}.wav',track,16000,subtype='FLOAT')
    residual=wave-tracks.sum(0)
    sf.write(output/'residual.wav',residual,16000,subtype='FLOAT')
    report={'status':'diagnostic_not_accepted','method':'restore automatically identified single-speaker regions','restore_policy':args.restore_policy,'restored_seconds':float(restore.sum()/16000),'speaker_ids':identities,'source_attribution':args.attributed,'residual_kind':'original mixture minus speaker tracks; may contain noise, missed speech and model error'}
    report.update(overlap_guard_seconds=args.overlap_guard_seconds,single_speaker_padding_seconds=args.single_speaker_padding_seconds,transition_fade_ms=args.transition_fade_ms)
    (output/'attribution.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__ == '__main__':
    main()
