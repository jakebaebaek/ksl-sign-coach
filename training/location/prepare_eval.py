"""Make frozen, whole-clip official Validation inputs; never train on these arrays."""
import argparse
import os
from pathlib import Path, PurePosixPath
import shutil
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
import zlib

import numpy as np

from extract_sign_features import FEATURE_DIM, extract_clip


TARGETS = ("0457", "1041")
OTHER_PLACES = ("0996", "1011", "1017", "1020", "1036", "1049")
CONTRASTS = ("0455", "1040")  # Same noun, shorter gloss. Do not label "other".
RECORDINGS = ("17", "18")


def save_features(clip, model, output):
    times, features = extract_clip(clip, model, sample_fps=10.0)
    if (features.shape != (len(times), FEATURE_DIM) or not len(times)
            or not np.isfinite(features).all() or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)):
        raise ValueError(f"Invalid sequence for {output.name}")
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as temp:
        part = Path(temp.name)
    try:
        np.savez_compressed(part, times=times, features=features)
        os.replace(part, output)
    finally:
        part.unlink(missing_ok=True)


def prepare(archive, cache, model, output):
    output.mkdir(parents=True, exist_ok=True)
    requested = [f"NIA_SL_SEN{sid}_REAL{rec}_F" for sid in TARGETS + OTHER_PLACES + CONTRASTS
                 for rec in RECORDINGS]
    with ZipFile(archive) as source:
        members = {}
        for member in source.infolist():
            name = PurePosixPath(member.filename)
            if name.suffix == ".mp4" and name.stem in requested:
                if name.stem in members:
                    raise ValueError(f"Duplicate archive entry for {name.stem}")
                members[name.stem] = member
        missing = set(requested) - members.keys()
        if missing:
            raise ValueError(f"Missing archive entries: {sorted(missing)}")
        for name in requested:
            member = members[name]
            cached_clip = cache / f"{name}.mp4"
            target = output / f"{name}.npz"
            if cached_clip.is_file():
                if (cached_clip.stat().st_size != member.file_size
                        or zlib.crc32(cached_clip.read_bytes()) != member.CRC):
                    raise ValueError(f"Cached clip differs from publisher archive: {cached_clip}")
                save_features(cached_clip, model, target)
            else:
                with NamedTemporaryFile(dir=output, suffix=".mp4", delete=False) as temp:
                    working_clip = Path(temp.name)
                try:
                    with source.open(member) as data, working_clip.open("wb") as fd:
                        shutil.copyfileobj(data, fd)
                    save_features(working_clip, model, target)
                finally:
                    working_clip.unlink(missing_ok=True)
            print(f"Prepared {target.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("archive", "cache", "model", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.cache, args.model, args.output)
