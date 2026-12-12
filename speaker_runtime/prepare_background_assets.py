"""部署时显式下载固定模型并校验哈希；不改动共享Python依赖。"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare_assets(destination, check=False):
    manifest = json.loads((Path(__file__).parent/'background_assets.json').read_text(encoding='utf8'))
    destination = Path(destination).resolve()
    if not check:
        destination.mkdir(parents=True, exist_ok=True)
    for group in ('yamnet', 'mel_band'):
        item = manifest[group]
        if group == 'yamnet':
            base = f"https://huggingface.co/{item['repository']}/resolve/{item['revision']}/"
        else:
            base = 'https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/'
        for filename, expected in item['files_sha256'].items():
            path = destination/filename
            if path.is_file():
                if sha256(path) != expected:
                    raise ValueError(f'已有模型校验失败，请检查后移走再安装：{path}')
            elif check:
                raise FileNotFoundError(path)
            else:
                temporary = path.with_suffix(path.suffix+'.part')
                try:
                    with urllib.request.urlopen(base+filename, timeout=60) as response, temporary.open('wb') as stream:
                        while block := response.read(1024*1024):
                            stream.write(block)
                    if sha256(temporary) != expected:
                        raise ValueError(f'下载模型校验失败：{filename}')
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            print(f'verified {filename}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', default=str(Path(__file__).parent/'models/background'))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    prepare_assets(args.destination, args.check)
