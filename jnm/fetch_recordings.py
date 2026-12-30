"""Fetch only the public macaque recordings listed in the paper's manifests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen

MANIFEST = json.loads(Path(__file__).with_name("recordings.json").read_text())
GROUPS = sorted({p.split("/")[0] for p in MANIFEST})


def verify(path, info):
    if path.stat().st_size != info["bytes"]:
        raise ValueError(f"Wrong size: {path.name}")
    algorithm = "sha256" if "sha256" in info else "md5"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, algorithm).hexdigest() != info[algorithm]:
            raise ValueError(f"Checksum mismatch: {path.name}")


def fetch(root, name, check_only=False):
    path = root / name
    spec = MANIFEST[name]
    if path.exists() or check_only:
        verify(path, spec)
        print("Verified", name, flush=True)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        try:
            with TemporaryDirectory(dir=path.parent) as tmpdir:
                tmp = Path(tmpdir) / path.name
                req = Request(spec["url"], headers={"User-Agent": "finger-velocity-reproduction/1"})
                with urlopen(req, timeout=150) as response, tmp.open("xb") as stream:
                    shutil.copyfileobj(response, stream, 1024 * 1024)
                verify(tmp, spec)
                if path.exists():
                    verify(path, spec)
                else:
                    tmp.rename(path)
                print("Downloaded and verified", name, flush=True)
                return
        except (OSError, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not retrieve {name}: {exc}") from exc
            time.sleep(2 ** (attempt + 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--group", choices=GROUPS + ["all"], nargs="+")
    group.add_argument("--file", nargs="+", help="Exact basename(s), including the extension")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    if args.file:
        selected = [p for p in MANIFEST if Path(p).name in args.file]
        missing = set(args.file) - {Path(p).name for p in selected}
        if missing:
            parser.error("Unknown files: " + ", ".join(sorted(missing)))
    else:
        selected = [p for p in MANIFEST if "all" in args.group or p.split("/")[0] in args.group]
    print(len(selected), "files,", sum(MANIFEST[p]["bytes"] for p in selected), "bytes", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda p: fetch(args.destination, p, args.check_only), selected))
