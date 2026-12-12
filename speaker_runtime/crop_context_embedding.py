"""实验适配器：只裁掉声纹输入的前后无目标区间，保留内部掩码。"""
import numpy as np
import torch
import torch.nn.functional as functional


class CroppedContextEmbedding:
    def __init__(self, embedding):
        self.embedding = embedding

    def __getattr__(self, name):
        return getattr(self.embedding, name)

    def __call__(self, waveforms, masks=None):
        if masks is None:
            return self.embedding(waveforms)
        # 实验使用最近邻插值定位裁剪区间，裁剪后仍保留非目标帧掩码。
        sample_masks = functional.interpolate(
            masks[:, None].float(), size=waveforms.shape[-1], mode='nearest'
        )[:, 0]
        embeddings = []
        for waveform, mask in zip(waveforms, sample_masks):
            active = torch.nonzero(mask > 0.5).flatten()
            start, end = 0, waveform.shape[-1]
            if len(active):
                padding = round(0.1 * self.sample_rate)
                start = max(0, int(active[0]) - padding)
                end = min(end, int(active[-1]) + padding + 1)
                if end - start < self.min_num_samples:
                    start, end = 0, waveform.shape[-1]
            embeddings.append(self.embedding(
                waveform[None, :, start:end], masks=mask[None, start:end]
            )[0])
        return np.stack(embeddings)
