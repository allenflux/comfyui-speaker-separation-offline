"""隔离环境中的音乐检测和去伴奏；输出与原始16k输入严格等长。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import soundfile as sf


def verify_assets(assets, group):
    """仅接受已固定的模型和配置；请求阶段不下载或更新权重。"""
    manifest = json.loads((Path(__file__).parent/'background_assets.json').read_text(encoding='utf8'))
    for filename, expected in manifest[group]['files_sha256'].items():
        digest = hashlib.sha256()
        with (assets/filename).open('rb') as source:
            for block in iter(lambda: source.read(1024*1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'背景处理模型校验失败: {filename}')


def decide_music(scores):
    """保守的初始路由规则，分数是模型输出，不是校准后的概率。"""
    scores = np.asarray(scores)
    if scores.size == 0 or not np.isfinite(scores).all():
        raise ValueError('无有效音乐检测帧')
    strong = scores >= 0.8
    longest = current = 0
    for value in strong:
        current = current + 1 if value else 0
        longest = max(longest, current)
    detected = longest >= 4 or float(strong.mean()) >= 0.2
    return {'decision': 'music_detected' if detected else 'bypass',
            'music_score_mean': float(scores.mean()), 'music_score_max': float(scores.max()),
            'strong_frame_fraction': float(strong.mean()), 'longest_strong_run_frames': longest,
            'thresholds': {'strong_score': 0.8, 'consecutive_frames': 4, 'strong_fraction': 0.2},
            'thresholds_calibrated': False}


def detect_music(source, assets):
    import onnxruntime as ort
    verify_assets(assets, 'yamnet')
    labels = list(csv.DictReader((assets/'yamnet_class_map.csv').open(encoding='utf8')))
    music_index = next(int(row['index']) for row in labels if row['display_name'] == 'Music')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(assets/'yamnet.onnx'), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    scores = []
    # 30.72s是0.48s帧步长的整数倍；附带下一窗的上下文，避免边界漏检。
    with sf.SoundFile(source) as audio:
        if audio.samplerate != 16000 or audio.channels != 1 or not len(audio):
            raise ValueError('检测输入必须为非空16k单声道音频')
        for start in range(0, len(audio), 491520):
            audio.seek(start)
            block = audio.read(491520 + 15360, dtype='float32')
            if not np.isfinite(block).all():
                raise ValueError('音频数值无效')
            prediction = session.run(['output_0'], {'waveform': block})[0]
            valid_frames = min(64, (len(audio)-start + 7679)//7680)
            scores.extend(prediction[:valid_frames, music_index].tolist())
    result = decide_music(scores)
    result.update(classifier='YAMNet (third-party ONNX conversion)',
                  classifier_revision='f25b741c2f0bdc6d7e6db24b5fddda23347dbafd', frames=len(scores))
    return result


def write_background(mixture_file, vocals_file, output):
    """在降采样前逐块相减，保留原始立体声时间轴。"""
    with sf.SoundFile(mixture_file) as mix, sf.SoundFile(vocals_file) as voice:
        if (mix.samplerate, mix.channels, mix.frames) != (voice.samplerate, voice.channels, voice.frames):
            raise ValueError('背景分离的人声和原音时间轴不匹配')
        with sf.SoundFile(output, 'w', samplerate=mix.samplerate, channels=mix.channels, subtype='PCM_24') as result:
            for block in mix.blocks(blocksize=65536, dtype='float32', always_2d=True):
                residual = block - voice.read(len(block), dtype='float32', always_2d=True)
                if not np.isfinite(residual).all():
                    raise ValueError('背景轨含无效数值')
                result.write(residual)


def extract_vocals(original, normalized, destination, assets, *, background=False):
    from importlib.metadata import version
    if version('audio-separator') != '0.48.0':
        raise RuntimeError('需要独立环境 audio-separator==0.48.0')
    from audio_separator.separator import Separator
    model = 'vocals_mel_band_roformer.ckpt'
    verify_assets(assets, 'mel_band')

    class LocalSeparator(Separator):
        def download_model_files(self, model_filename):
            # 固定本地模型映射，避免SDK在推理请求期间拉取远端模型清单。
            if model_filename != model:
                raise ValueError('不支持的去伴奏模型')
            self.model_is_uvr_vip = False
            self.model_friendly_name = 'Mel-Band RoFormer Vocals'
            return (model, 'MDXC', self.model_friendly_name, str(assets/model),
                    'vocals_mel_band_roformer.yaml')
    directory = destination.parent/'mel_band'
    directory.mkdir()
    # 从原始媒体解码，避免让音乐分离模型只能看到已降采样的16k音频。
    decoded = directory/'source.wav'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(original), '-map', '0:a:0',
                    '-vn', '-ac', '2', '-ar', '44100', '-c:a', 'pcm_f32le', str(decoded)],
                   check=True, timeout=3600)
    if background:
        with sf.SoundFile(decoded) as mix:
            silent = all(not np.any(block) for block in mix.blocks(blocksize=65536, dtype='float32'))
        if silent:
            shutil.copyfile(decoded, destination.parent/'background.wav')
            shutil.copyfile(normalized, destination)
            return {'model': None, 'length_adjustment_samples': 0, 'quality_verified': False}
    separator = LocalSeparator(model_file_dir=str(assets), output_dir=str(directory),
                          normalization_threshold=1.0 if background else 0.9,
                          output_format='WAV', output_single_stem='Vocals', use_soundfile=True)
    separator.load_model(model_filename=model)
    files = separator.separate(str(decoded), custom_output_names={'Vocals': 'vocals'})
    if len(files) != 1:
        raise ValueError('Mel-Band未返回唯一人声轨')
    vocals = Path(files[0])
    if not vocals.is_absolute():
        vocals = directory/vocals
    vocals = vocals.resolve()
    if not vocals.is_relative_to(directory.resolve()) or not vocals.is_file():
        raise ValueError('Mel-Band输出文件无效')
    if background:
        write_background(decoded, vocals, destination.parent/'background.wav')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(vocals), '-ac', '1',
                    '-ar', '16000', '-c:a', 'pcm_f32le', str(destination)], check=True, timeout=3600)
    waveform, rate = sf.read(destination, dtype='float32')
    expected = sf.info(normalized).frames
    if rate != 16000 or abs(len(waveform)-expected) > 1600:
        raise ValueError('去伴奏输出时长偏差超过100ms')
    if not np.isfinite(waveform).all() or (not background and not np.any(waveform)):
        raise ValueError('去伴奏输出无效或全静音')
    adjustment = expected-len(waveform)
    waveform = np.pad(waveform[:expected], (0, max(0, adjustment)))
    sf.write(destination, waveform, 16000, subtype='FLOAT')
    return {'model': model, 'length_adjustment_samples': adjustment, 'quality_verified': False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', required=True)
    parser.add_argument('--normalized', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--assets', required=True)
    parser.add_argument('--report', required=True)
    parser.add_argument('--detect-only', action='store_true')
    parser.add_argument('--background', action='store_true')
    args = parser.parse_args()
    report = {'status': 'degraded', 'route': 'original', 'quality_verified': False}
    try:
        report.update(detect_music(Path(args.normalized), Path(args.assets)))
        if (args.background or report['decision'] == 'music_detected') and not args.detect_only:
            report.update(extract_vocals(Path(args.original), Path(args.normalized),
                                        Path(args.output), Path(args.assets), background=args.background))
            if report['decision'] == 'music_detected':
                report['route'] = 'mel_band_vocals'
        report['status'] = 'detection_only' if args.detect_only else 'completed'
    except Exception as error:
        report.update(status='degraded', route='original', error_type=type(error).__name__, reason=str(error))
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
