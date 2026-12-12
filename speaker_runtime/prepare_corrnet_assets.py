"""在部署阶段安装固定版本 SR-CorrNet-SS 源码和权重。"""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from prepare_background_assets import sha256


SOURCE_REVISION = '7340365b9cc9a021bf7d400f52fce4b88593b67a'
SOURCE_URL = f'https://codeload.github.com/dmlguq456/SR_CorrNet_SS/tar.gz/{SOURCE_REVISION}'
ARCHIVE_SHA256 = '6170581b0d8c024f8c58efdded4e3b6944fefb086353c11f1e8e83b4982d77b8'
SOURCE_TREE_SHA256 = '9a9008d76d4839dfb41894ace11c04129fea3c9abbb64857f865f03e64f170ea'
WEIGHT_REVISION = 'e92af46a2bc3b7f53c14a951c4cc551abea6d637'
MODEL_URL = f'https://huggingface.co/shinuh/sr-corrnet-ss-1ch-wsj-var-2-5spk/resolve/{WEIGHT_REVISION}/'
MODEL_FILES = {
    'config.yaml': '9364e212204455ddf81d0b137fcc56a7d703796d96c781c96eccb99326008ea3',
    'model.pt': 'ad11a043505b178d550691088427d87e6bcb8cab824dbc60c3c72866cd4f5a40',
}


def verify_weights(assets):
    for filename, expected in MODEL_FILES.items():
        path = assets/'sr_weights'/filename
        if sha256(path) != expected:
            raise ValueError(f'SR-CorrNet资源校验失败：{path}')


def verify_assets(assets):
    source = assets/'src_sr'
    package = source/'sr_corrnet'
    files = [source/'LICENSE', *(p for p in package.rglob('*') if p.is_file() and p.suffix in ('.py', '.yaml'))]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(source).as_posix()):
        name = path.relative_to(source).as_posix().encode()
        digest.update(name + b'\0' + bytes.fromhex(sha256(path)))
    if digest.hexdigest() != SOURCE_TREE_SHA256:
        raise ValueError(f'SR-CorrNet源码校验失败：{source}')
    verify_weights(assets)


def download(url, target, expected):
    with urlopen(url, timeout=60) as response, target.open('wb') as stream:
        shutil.copyfileobj(response, stream, length=1024*1024)
    if sha256(target) != expected:
        raise ValueError(f'下载校验失败：{target.name}')


def unpack_source(archive_path, destination):
    with tarfile.open(archive_path, 'r:gz') as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            parts = path.parts[1:]
            if not parts or (parts != ('LICENSE',) and parts[0] != 'sr_corrnet'):
                continue
            if path.is_absolute() or '..' in parts:
                raise ValueError('SR-CorrNet源码包含无效路径')
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError('SR-CorrNet源码包含不支持的文件类型')
            target = destination.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as stream, target.open('xb') as output:
                shutil.copyfileobj(stream, output)


def prepare_assets(destination, check=False):
    destination = destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink() or check:
        verify_assets(destination)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.corrnet-', dir=destination.parent) as directory:
        temporary = Path(directory)
        archive = temporary/'source.tar.gz'
        assets = temporary/'assets'
        weights = assets/'sr_weights'
        weights.mkdir(parents=True)
        download(SOURCE_URL, archive, ARCHIVE_SHA256)
        unpack_source(archive, assets/'src_sr')
        for filename, expected in MODEL_FILES.items():
            download(MODEL_URL+filename, weights/filename, expected)
        verify_assets(assets)
        assets.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', required=True, type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    prepare_assets(args.destination, args.check)
    print(f'SR-CorrNet资产已校验：{args.destination}', flush=True)
