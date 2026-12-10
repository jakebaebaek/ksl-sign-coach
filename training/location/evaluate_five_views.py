"""Replay the two held-out signers' eight questions through the shipped web classifier."""
import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from extract_sign_features import extract_clip


ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "evaluation" / "sentence-clips.csv"


def evaluate(archive, output):
    with RECORDS.open(encoding="utf-8-sig", newline="") as source:
        truth = {row["clip_id"]: row["expected"] for row in csv.DictReader(source)}
    if len(truth) != 80:
        raise ValueError("Expected 80 evaluation clips")
    results = []
    classify_code = """import {readFileSync} from 'node:fs';
        import {classify} from './dist/location-model.mjs';
        const model=JSON.parse(readFileSync('./dist/location-weights.json','utf8'));
        const frames=JSON.parse(readFileSync(0,'utf8'));
        console.log(classify(frames,model).label);"""
    with ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        entries = {}
        for member in z.infolist():
            name = PurePosixPath(member.filename)
            if name.suffix.lower() == ".mp4" and name.stem in truth:
                if name.stem in entries:
                    raise ValueError(f"Duplicate archive member: {name.stem}")
                entries[name.stem] = member
        if set(entries) != set(truth):
            raise ValueError(f"Missing clips: {sorted(set(truth) - set(entries))}")
        for index, (clip_id, expected) in enumerate(truth.items(), 1):
            # Keep at most one working MP4. Ground truth is used only after inference.
            clip = Path(tmp) / "sample.mp4"
            with z.open(entries[clip_id]) as src, clip.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            _, features = extract_clip(clip, ROOT / "dist/vision/holistic_landmarker.task", sample_fps=10.0)
            outcome = subprocess.run(
                ["node", "--input-type=module", "-e", classify_code],
                cwd=ROOT, input=json.dumps(features.tolist(), allow_nan=False),
                text=True, capture_output=True, check=True,
            ).stdout.strip()
            results.append({"clip_id": clip_id, "expected": expected, "predicted": outcome})
            print(f"{index}/80  {clip_id}  {outcome}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["clip_id", "expected", "predicted"])
        writer.writeheader()
        writer.writerows(results)
    print(Counter((r["expected"], r["predicted"]) for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    evaluate(args.archive, args.output)
