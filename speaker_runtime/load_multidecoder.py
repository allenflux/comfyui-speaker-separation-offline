"""加载已固定版本的公开自动人数模型，供诊断程序复用。"""
from pathlib import Path
import sys
import torch
from huggingface_hub import hf_hub_download
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping


def load_model(root):
    sys.path.insert(0, str(Path(root) / 'vendor'))
    from MultiDecoderDPRNN_model import MultiDecoderDPRNN
    cache = str(Path(root) / 'models/multidecoder')
    base_path = hf_hub_download('JunzheJosephZhu/MultiDecoderDPRNN', 'pytorch_model.bin', revision='cc9bb5b89e258919fa7893add25113e5552d849e', cache_dir=cache, local_files_only=True)
    with torch.serialization.safe_globals([ModelCheckpoint, EarlyStopping]):
        base = torch.load(base_path, map_location='cpu', weights_only=True)
    config = dict(base['model_args']); config['n_srcs'] = [1, 2, 3, 4, 5]
    model = MultiDecoderDPRNN(**config)
    path = hf_hub_download('Namadgi/MultiDecoderDPRNN-finetuned', 'weights/dprnn_rys_weights.pt', revision='679e897ad3221b7b14598ce29fe874155cb6a5cc', cache_dir=cache, local_files_only=True)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()
