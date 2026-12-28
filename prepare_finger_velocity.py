"""Assemble the finger-velocity analysis with the corrected reaching estimators."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'Finger_Velocity_Analysis.zip'
SOURCE_SHA256 = 'a26a6972e38483b43a173442f227dfee25670eddff2c22df0377c0694f2f0e7e'
MODULES = ('estimators.py', 'nested_estimators.py', 'pipeline_nested_estimators.py')
MODULE_DIR = Path('analysis/finger_and_benchmarks/neural_evidence')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New analysis directory')
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument('--source-only', action='store_true', help='Skip saved fits and predictions')
    opts.add_argument('--archive', type=Path, help='Use the local November data archive offline')
    args = parser.parse_args()
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        parser.error('Use the source ZIP from this revision.')
    out = args.destination.resolve()
    if out.exists():
        parser.error('Please choose a new destination directory.')
    modules = {MODULE_DIR / name: (ROOT / 'finger_velocity' / name).read_bytes()
               for name in MODULES}
    with ZipFile(SOURCE) as z:
        out.mkdir(parents=True)
        for entry in z.namelist():
            path = PurePosixPath(entry)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Unexpected member name')
            dest = out / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            if entry == 'README.md':
                data = (ROOT / 'README.md').read_bytes()
            elif Path(path) in modules:
                data = modules.pop(Path(path))
            else:
                data = z.read(entry)
            with dest.open('xb') as stream:
                stream.write(data)
    if modules:
        raise ValueError('Source ZIP is missing an expected estimator module')
    helper = out / 'restore_results.py'
    helper.write_bytes((ROOT / 'finger_velocity' / helper.name).read_bytes())
    if not args.source_only:
        cmd = [sys.executable, str(helper)]
        if args.archive is not None:
            cmd.append(str(args.archive.resolve()))
        subprocess.run(cmd, check=True)
    print('Analysis directory:', out)

if __name__ == '__main__':
    main()
