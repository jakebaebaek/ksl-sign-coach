"""Experimental, closed-set 1–10 baseline. No publication or production model writes.

Uses user-confirmed, visually reviewed intervals from ONE person's ONE video.
The chronological holdout is a within-video pilot, not independent-user accuracy.
Unlabelled frames, transitions and no-hand frames are never made into 'other'.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import time

import numpy as np
import torch

LABELS = [str(i) for i in range(1, 11)]
CONFIG = {"seed": 42, "epochs": 1000, "learningRate": 0.03,
          "weightDecay": 0.01, "optimizer": "Adam", "initialization": "zero",
          "batch": "all-training-frames", "classWeights": "inverse-train-frequency",
          "temporalBoundarySeconds": 31, "testTuning": False,
          "dtype": "float32", "device": "cpu", "threads": 1}
INPUT_SPEC = {
    "dimensions": 210,
    "coordinates": "[x, y * originalHeight / originalWidth, z]",
    "pairs": "a=0..20, b=a+1..20",
    "scale": "(distance(5,17) + distance(0,9)) / 2",
    "fittedNormalization": None,
    "sameFeatureDefinitionAs": "dist/vision/digits.mjs",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def features(points, width, height):
    require(type(width) is int and type(height) is int and width > 0 and height > 0,
            "Invalid original frame dimensions")
    require(isinstance(points, list) and len(points) == 21, "Exactly 21 points required")
    require(all(isinstance(p, dict) and all(number(p.get(k)) for k in ("x", "y", "z"))
                for p in points), "Non-finite or missing landmark coordinate")
    xyz = np.array([[p["x"], p["y"] * height / width, p["z"]] for p in points], dtype=np.float64)
    distance = lambda a, b: math.hypot(*(xyz[a] - xyz[b]))
    scale = (distance(5, 17) + distance(0, 9)) / 2
    require(math.isfinite(scale) and scale >= 1e-5, "Degenerate hand scale")
    result = np.array([distance(a, b) / scale for a in range(21) for b in range(a + 1, 21)])
    require(result.shape == (210,) and np.isfinite(result).all(), "Invalid features")
    return result


def load_samples(data, manifest):
    """Refuse unchecked labels, reuse of frames, or temporal leakage before fitting."""
    require(manifest.get("scope") == "user-confirmed-personal-prototype", "Unapproved manifest scope")
    require(manifest.get("performedHand") == "right", "Confirmed actual right hand required")
    source_sha = data.get("source", {}).get("sha256")
    require(isinstance(source_sha, str) and re.fullmatch(r"[a-f0-9]{64}", source_sha), "Invalid source hash")
    require(source_sha == manifest.get("sourceSha256"), "Source video hash mismatch")
    require(isinstance(data.get("frames"), list) and data["frames"], "No raw observations")
    index = {}
    previous_index, previous_time = -1, -1.0
    for frame in data["frames"]:
        require(isinstance(frame, dict), "Invalid raw observation")
        frame_id, timestamp = frame.get("frameIndex"), frame.get("videoTimestampMs")
        require(type(frame_id) is int and frame_id > previous_index, "Duplicate or unordered raw frame IDs")
        require(number(timestamp) and timestamp > previous_time, "Unordered raw timestamps")
        index[frame_id] = frame
        previous_index, previous_time = frame_id, timestamp
    segments = manifest.get("segments")
    require(isinstance(segments, list) and segments, "No reviewed segments")
    rows, ids, used = [], set(), set()
    last_end = -1.0
    for segment in segments:
        require(isinstance(segment, dict), "Invalid segment")
        segment_id = segment.get("id")
        require(isinstance(segment_id, str) and segment_id and segment_id not in ids, "Duplicate segment ID")
        ids.add(segment_id)
        require(segment.get("experimentalEligible") is True, "Segment is not reviewed for this experiment")
        label, split = segment.get("label"), segment.get("split")
        require(label in LABELS and split in ("train", "test"), "Invalid label or split")
        start, end = segment.get("startSeconds"), segment.get("endSeconds")
        require(number(start) and number(end) and 0 <= start <= end and start > last_end,
                "Overlapping or unordered intervals")
        last_end = end
        require((split == "train" and end < 31) or (split == "test" and start >= 31),
                "Temporal split violation: training <31s; test >=31s")
        frame_ids = segment.get("frameIndices")
        require(isinstance(frame_ids, list) and frame_ids, "Empty segment")
        require(all(type(i) is int for i in frame_ids) and frame_ids == sorted(set(frame_ids)),
                "Duplicate or unordered selected frame IDs")
        for frame_id in frame_ids:
            require(frame_id not in used and frame_id in index, "Frame reused or missing")
            used.add(frame_id)
            frame = index[frame_id]
            require(start * 1000 <= frame["videoTimestampMs"] <= end * 1000,
                    "Selected frame lies outside reviewed interval")
            require(isinstance(frame.get("hands"), list) and len(frame["hands"]) == 1,
                    "Selected observation must have one hand")
            values = features(frame["hands"][0].get("landmarks"), frame.get("width"), frame.get("height"))
            rows.append({"frameIndex": frame_id, "videoTimestampMs": frame["videoTimestampMs"],
                         "segmentId": segment_id, "label": label, "split": split, "features": values})
    for split in ("train", "test"):
        require({r["label"] for r in rows if r["split"] == split} == set(LABELS),
                f"All ten classes are required in {split}")
    return rows


def fit_linear(x, y):
    """Fixed configuration, train data only; no validation/test dependent decisions."""
    torch.set_num_threads(CONFIG["threads"])
    torch.manual_seed(CONFIG["seed"])
    torch.use_deterministic_algorithms(True)
    inputs = torch.tensor(x, dtype=torch.float32)
    targets = torch.tensor(y, dtype=torch.long)
    counts = torch.bincount(targets, minlength=10)
    require(bool(torch.all(counts > 0)), "Missing training class")
    weights = len(y) / (10 * counts.to(torch.float32))
    model = torch.nn.Linear(210, 10)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learningRate"],
                                 weight_decay=CONFIG["weightDecay"], betas=(0.9, 0.999), eps=1e-8)
    initial = float(loss_fn(model(inputs), targets).detach())
    for _ in range(CONFIG["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(inputs), targets)
        require(bool(torch.isfinite(loss)), "Non-finite training loss")
        loss.backward()
        optimizer.step()
    final = float(loss_fn(model(inputs), targets).detach())
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "Non-finite trained weight")
    model.eval()
    return model, {"weightedCrossEntropyBefore": initial, "weightedCrossEntropyAfter": final,
                   "trainClassWeights": weights.tolist()}


def metrics(rows, predictions, scores=None):
    require(len(rows) == len(predictions) and len(rows) > 0, "Empty or mismatched evaluation")
    confusion = np.zeros((10, 10), dtype=int)
    records = []
    for i, (row, predicted) in enumerate(zip(rows, predictions)):
        expected = LABELS.index(row["label"])
        predicted = int(predicted)
        confusion[expected, predicted] += 1
        records.append({k: row[k] for k in ("frameIndex", "videoTimestampMs", "segmentId", "label")})
        records[-1].update({"predicted": LABELS[predicted], "correct": predicted == expected})
        if scores is not None:
            records[-1]["uncalibratedSoftmaxScore"] = float(scores[i, predicted])
            records[-1]["uncalibratedSoftmaxScores"] = [float(value) for value in scores[i]]
    per_class = {}
    for i, label in enumerate(LABELS):
        support = int(confusion[i].sum())
        per_class[label] = {"support": support, "correct": int(confusion[i, i]),
                            "recall": float(confusion[i, i] / support) if support else None}
    segments = []
    for segment_id in dict.fromkeys(r["segmentId"] for r in records):
        selected = [r for r in records if r["segmentId"] == segment_id]
        counts = Counter(r["predicted"] for r in selected)
        winners = [label for label, count in counts.items() if count == max(counts.values())]
        # Tied majority is unresolved and counted as incorrect, never broken with the target label.
        predicted = winners[0] if len(winners) == 1 else None
        segments.append({"segmentId": segment_id, "label": selected[0]["label"], "predicted": predicted,
                         "correct": predicted == selected[0]["label"], "frameCount": len(selected)})
    return {"frameCount": len(rows), "correctFrames": int(np.trace(confusion)),
            "frameAccuracy": float(np.trace(confusion) / len(rows)),
            "macroRecall": float(np.mean([v["recall"] for v in per_class.values() if v["recall"] is not None])),
            "labels": LABELS, "confusionRowsActualColumnsPredicted": confusion.tolist(),
            "perClass": per_class, "segmentCount": len(segments),
            "correctSegments": sum(s["correct"] for s in segments),
            "segmentMajorityAccuracy": sum(s["correct"] for s in segments) / len(segments),
            "segments": segments, "framePredictions": records}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def run(args):
    data = json.loads(args.coordinates.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    require(manifest.get("coordinateFileSha256") == sha(args.coordinates),
            "Reviewed coordinate file hash mismatch")
    rows = load_samples(data, manifest)
    require(not args.output.exists() or not any(args.output.iterdir()), "Output directory must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    x_train = np.array([r["features"] for r in train])
    y_train = np.array([LABELS.index(r["label"]) for r in train])
    prototypes = np.stack([x_train[y_train == c].mean(axis=0) for c in range(10)])
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    model, losses = fit_linear(x_train, y_train)
    cpu_seconds, wall_seconds = time.process_time() - start_cpu, time.perf_counter() - start_wall
    report = {"scope": "same-person-same-video-chronological-pilot", "experimental": True,
              "deployable": False, "classes": LABELS, "otherClassPresent": False,
              "newUserAccuracyMeasured": False, "iPhoneMeasured": False,
              "detectorPythonJavaScriptParityMeasured": False,
              "scoreCalibrationMeasured": False, "testUsedForSelectionOrTuning": False,
              "config": CONFIG, "inputSpec": INPUT_SPEC,
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__},
              "sourceVideoSha256": manifest["sourceSha256"], "coordinatesSha256": sha(args.coordinates),
              "manifestSha256": sha(args.manifest), "trainerSha256": sha(__file__),
              "extractor": data.get("extractor"), "parameterCount": sum(p.numel() for p in model.parameters()),
              "linearFitCpuSeconds": cpu_seconds, "linearFitWallSeconds": wall_seconds,
              "loss": losses, "models": {"nearestCentroid": {}, "linear": {}}}
    for split, selected in (("train", train), ("test", test)):
        x = np.array([r["features"] for r in selected])
        nearest = np.argmin(((x[:, None] - prototypes[None]) ** 2).sum(axis=2), axis=1)
        with torch.no_grad():
            probabilities = torch.softmax(model(torch.tensor(x, dtype=torch.float32)), dim=1).numpy()
        report["models"]["nearestCentroid"][split] = metrics(selected, nearest)
        report["models"]["linear"][split] = metrics(selected, probabilities.argmax(axis=1), probabilities)
    torch.save(model.state_dict(), args.output / "linear_digit10_experimental.pt")
    write_json(args.output / "linear_digit10_experimental.json", {
        "experimental": True, "deployable": False, "labels": LABELS,
        "weights": model.weight.detach().tolist(), "bias": model.bias.detach().tolist(),
        "inputSpec": INPUT_SPEC, "otherClassPresent": False, "threshold": None,
        "notice": "Closed-set personal pilot. Scores are uncalibrated. Not a replacement for production digits.json."})
    write_json(args.output / "nearest_centroid_experimental.json", {
        "experimental": True, "deployable": False, "labels": LABELS,
        "prototypes": prototypes.tolist(), "distance": "squared-Euclidean", "inputSpec": INPUT_SPEC})
    report["artifacts"] = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
                           for p in sorted(args.output.iterdir()) if p.is_file()}
    write_json(args.output / "training_report.json", report)
    print(json.dumps({"trainFrames": len(train), "testFrames": len(test),
        "nearestCentroidTest": report["models"]["nearestCentroid"]["test"]["frameAccuracy"],
        "linearTest": report["models"]["linear"]["test"]["frameAccuracy"],
        "parameters": report["parameterCount"], "experimental": True, "deployable": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
