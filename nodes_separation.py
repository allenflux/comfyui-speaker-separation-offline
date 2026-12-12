"""自动输出所有人物音轨；不挑选克隆素材、不执行语音克隆。"""
import json
from pathlib import Path
import uuid
import tempfile
import shutil

from .separation_runtime import run_separation


class AutomaticSpeakerSeparation:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'media_file': ('STRING', {
            'default': '',
            'tooltip': 'ComfyUI input目录中的音频/视频文件名，或服务器上的绝对路径。自动判断人物，无需参考声音。',
        })}}

    RETURN_TYPES = ('AUDIO', 'STRING', 'STRING')
    RETURN_NAMES = ('人物音轨', '人物编号', '结果JSON')
    OUTPUT_IS_LIST = (True, True, False)
    FUNCTION = 'run'
    CATEGORY = '音频/说话人分离'
    OUTPUT_NODE = True

    def run(self, media_file):
        import folder_paths

        if not media_file.strip():
            raise ValueError('请提供音频或视频文件')
        source = Path(media_file.strip()).expanduser()
        if not source.is_absolute():
            source = Path(folder_paths.get_input_directory())/source
        if not source.is_file():
            raise ValueError(f'媒体文件不存在：{source}')
        output_root = Path(folder_paths.get_output_directory()).resolve()
        job = output_root/'speaker_separation'/uuid.uuid4().hex
        report = run_separation(source, job/'work')
        return _deliver(output_root, job, report, background=False)


class SpeakerSeparationProcess:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'source': ('AUDIO,STRING', {'forceInput': True})}}

    RETURN_TYPES = ('SPEAKER_SEPARATION_RESULT',)
    FUNCTION = 'run'
    CATEGORY = '音频/说话人分离'

    def run(self, source):
        import folder_paths
        import soundfile as sf

        output_root = Path(folder_paths.get_output_directory()).resolve()
        job = output_root/'speaker_separation'/uuid.uuid4().hex
        if isinstance(source, str):
            report = run_separation(source, job/'work', background=True)
        else:
            # URL 音频加载器输出 [batch, channels, samples]；这里只写私有临时输入。
            wave = source['waveform']
            if wave.ndim != 3 or wave.shape[0] != 1 or not wave.shape[-1]:
                raise ValueError('需要一条非空的音频输入')
            with tempfile.TemporaryDirectory(dir=folder_paths.get_temp_directory()) as scratch:
                path = Path(scratch)/'source.wav'
                sf.write(path, wave[0].detach().cpu().float().numpy().T, source['sample_rate'], subtype='FLOAT')
                report = run_separation(path, job/'work', background=True)
        return ((output_root, job, report),)


class SpeakerSeparationResult:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'separation': ('SPEAKER_SEPARATION_RESULT',)}}

    RETURN_TYPES = ()
    FUNCTION = 'save'
    CATEGORY = '音频/说话人分离'
    OUTPUT_NODE = True

    def save(self, separation):
        delivery = _deliver(*separation, background=True)
        return {'ui': delivery['ui'], 'result': ()}


def _deliver(output_root, job, report, *, background):
    import numpy as np
    import soundfile as sf

    audio_list, speaker_ids, previews, tracks = [], [], [], []
    decoded = []
    peak = 0.0
    for item in report.get('speaker_tracks', []):
        waveform, rate = sf.read(item['file'], dtype='float32', always_2d=True)
        if rate != report['sample_rate'] or len(waveform) != item['samples'] or not np.isfinite(waveform).all():
            raise RuntimeError('人物音轨采样率、长度或数值无效')
        peak = max(peak, float(np.max(np.abs(waveform))))
        decoded.append((waveform, rate))
    unresolved = report.get('unresolved_audio')
    unresolved_decoded = None
    if unresolved:
        waveform, rate = sf.read(unresolved['file'], dtype='float32', always_2d=True)
        if rate != report['sample_rate'] or len(waveform) != unresolved['samples'] or not np.isfinite(waveform).all():
            raise RuntimeError('待归属音轨采样率、长度或数值无效')
        peak = max(peak, float(np.max(np.abs(waveform))))
        unresolved_decoded = (waveform, rate)
    preview_gain = min(1.0, 0.95/max(peak, 1e-12))
    for index, item in enumerate(report.get('speaker_tracks', [])):
        waveform, rate = decoded[index]
        # 张量保留浮点结果；试听副本使用浏览器兼容的PCM16。
        if not background:
            import torch
            audio_list.append({'waveform': torch.from_numpy(waveform.T.copy()).unsqueeze(0), 'sample_rate': rate})
        speaker_ids.append(item['speaker'])
        filename = f'speaker_{index:03d}.wav'
        sf.write(job/filename, waveform*preview_gain, rate, subtype='PCM_16')
        preview = {'filename': filename, 'subfolder': job.relative_to(output_root).as_posix(), 'type': 'output'}
        previews.append(preview)
        tracks.append({'speaker_id': item['speaker'], 'audio': preview, 'float_file': item['file'], 'samples': len(waveform)})
    unresolved_result = None
    if unresolved_decoded is not None:
        waveform, rate = unresolved_decoded
        sf.write(job/'unresolved_audio.wav', waveform*preview_gain, rate, subtype='PCM_16')
        preview = {'filename': 'unresolved_audio.wav', 'subfolder': job.relative_to(output_root).as_posix(), 'type': 'output'}
        previews.append(preview)
        # 不加入人物张量列表或编号，避免下游把未知/混合声音当成一个人。
        unresolved_result = {'kind': 'unresolved_not_a_speaker', 'audio': preview,
                             'float_file': unresolved['file'], 'samples': len(waveform),
                             'label': '待归属声音（可能含噪声，不是人物轨）'}
    diarization = []
    if report.get('diarization'):
        diarization = json.loads(Path(report['diarization']).read_text(encoding='utf8'))['segments']
    result = {'schema_version': 1, 'status': report['status'],
              'quality_status': report['quality_status'], 'tracks': tracks,
              'preprocessing': report.get('preprocessing'),
              'separation': report.get('separation'),
              'identity_retry': report.get('identity_retry'),
              'requires_review': report.get('requires_review', False),
              'coverage': report.get('coverage'), 'unresolved_audio': unresolved_result,
              'segments': diarization, 'sample_rate': report.get('sample_rate'),
              'seconds': report.get('seconds'), 'preview_gain': preview_gain, 'limitations': report.get('limitations', []),
              'manifest_file': str(job/'work/manifest.json'), 'residual_file': report.get('residual')}
    if background:
        background_path = job/'work/background.wav'
        if not background_path.is_file():
            raise ValueError('缺少独立背景轨')
        info = sf.info(background_path)
        if info.channels != 2 or info.samplerate != 44100 or abs(info.duration - report['seconds']) > 0.001:
            raise ValueError('背景轨的声道或时间轴无效')
        shutil.copyfile(background_path, job/'background.wav')
        result['background_audio'] = {'filename': 'background.wav', 'subfolder': job.relative_to(output_root).as_posix(), 'type': 'output'}
        previews.append(result['background_audio'])
    result_json = json.dumps(result, ensure_ascii=False)
    (job/'result.json').write_text(result_json, encoding='utf8')
    result_file = {'filename': 'result.json', 'subfolder': job.relative_to(output_root).as_posix(), 'type': 'output'}
    return {'ui': {'audio': previews, 'files': [result_file]}, 'result': (audio_list, speaker_ids, result_json)}

NODE_CLASS_MAPPINGS = {
    'AutomaticSpeakerSeparation': AutomaticSpeakerSeparation,
    'SpeakerSeparationProcess': SpeakerSeparationProcess,
    'SpeakerSeparationResult': SpeakerSeparationResult,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    'AutomaticSpeakerSeparation': '自动说话人分离',
    'SpeakerSeparationProcess': '说话人及背景分离',
    'SpeakerSeparationResult': '说话人分离结果',
}
