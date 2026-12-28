"""Populate the corrected source tree with verified saved results, without replacing code."""
from collections import Counter
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile
import argparse
import shutil

ROOT = Path(__file__).resolve().parent
DIGEST = '950528888b2d61efaa212225764460fd2c67b8b36b6fbd7f34d5385ffccd22a3'
SOURCES = (
    'https://github.com/gwkuqgfkqe/neural-decoder-context-audit/releases/download/finger-velocity-2026-11/Finger_Velocity_Code_and_Data.zip',
    'https://api.github.com/repos/gwkuqgfkqe/neural-decoder-context-audit/releases/assets/773548347',
)
COUNTS = {
    'analysis/finger_and_benchmarks/fits': 460,
    'analysis/finger_and_benchmarks/predictions': 346,
    'analysis/reaching/models': 120,
}

def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()

def download(path):
    for url in SOURCES:
        try:
            req = Request(url, headers={'Accept': 'application/octet-stream', 'User-Agent': 'finger-velocity-results'})
            with urlopen(req, timeout=120) as response, path.open('wb') as out:
                shutil.copyfileobj(response, out)
            if digest(path) == DIGEST:
                return
            reason = 'checksum mismatch'
        except OSError as exc:
            reason = str(exc)
    raise SystemExit('Could not retrieve the archived data (' + reason + '). Supply the local release ZIP as an argument.')

def restore(path):
    if digest(path) != DIGEST:
        raise SystemExit('Wrong archive or incomplete download. No files changed.')
    with ZipFile(path) as source:
        paths = [PurePosixPath(n) for n in source.namelist() if str(PurePosixPath(n).parent) in COUNTS]
        if len(set(paths)) != len(paths) or Counter(str(p.parent) for p in paths) != COUNTS:
            raise SystemExit('Unexpected archive layout.')
        new = []
        for p in paths:
            dest = ROOT / p
            if p.suffix not in ('.npz', '.json') or not dest.resolve().is_relative_to(ROOT):
                raise SystemExit('Unexpected location: ' + str(p))
            if dest.exists():
                if dest.read_bytes() != source.read(str(p)):
                    raise SystemExit('Existing results differ: ' + str(p))
            else:
                new.append(p)
        for p in new:
            dest = ROOT / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = source.read(str(p))
            with dest.open('xb') as f:
                f.write(data)
    print(f'Verified {len(paths)} result files. Added {len(new)}. No code replaced.')

if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('archive', nargs='?', type=Path, help='Local copy of the original November release ZIP')
    archive = args.parse_args().archive
    if archive is not None:
        restore(archive)
    else:
        with TemporaryDirectory() as cache:
            archive = Path(cache) / 'results.zip'
            download(archive)
            restore(archive)
