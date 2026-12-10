"""Compare frozen location models on whole front-view clips from AI Hub Validation.

Training is a flat directory with manifest.json mapping stems to ordered
{start, end, gloss} segments and matching <stem>.npz coordinate files. Only the
baseline fit reads the manifest. Neither classifier receives annotation timings.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np


LABELS = ("toilet", "information", "other")
TARGETS = {"0457": ("toilet", "화장실"), "1041": ("information", "안내소")}
NEGATIVE_IDS = ("0996", "1011", "1017", "1020", "1036", "1049")
CONTRAST_IDS = ("0455", "1040")
VALIDATION_RECORDINGS = ("17", "18")
RIDGE = 1.0
STEM_RE = re.compile(r"NIA_SL_SEN(\d{4})_REAL(\d{2})_([A-Z])")


def read_features(path):
    with np.load(path, allow_pickle=False) as archive:
        x = archive["features"]
    if x.ndim != 2 or x.shape[1] != 104 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Invalid [time,104] sequence in {path}")
    return x


def pooled(features):
    """Means in three consecutive equal-duration bins, including detection masks."""
    n = len(features)
    return np.concatenate([
        features[j*n//3:max(j*n//3+1, (j+1)*n//3)].mean(axis=0)
        for j in range(3)
    ]).astype(np.float64)


def fit_baseline(training, manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    vectors, labels, excluded = [], [], []
    fingerprint = hashlib.sha256()
    for stem, segments in sorted(rows.items()):
        match = STEM_RE.fullmatch(stem)
        if match is None:
            raise ValueError(f"Unexpected training video stem {stem!r}")
        sentence, recording, view = match.groups()
        if recording in VALIDATION_RECORDINGS:
            raise ValueError(f"Validation recording appears in the training manifest: {stem}")
        gloss = [segment["gloss"] for segment in segments]
        if not gloss:
            raise ValueError(f"Empty training annotation: {stem}")
        if sentence in TARGETS:
            label, noun = TARGETS[sentence]
            if gloss != [noun, "곳", "무엇"]:
                raise ValueError(f"Target ID has nonmatching gloss: {stem} {gloss!r}")
        elif any(noun in gloss for _, noun in TARGETS.values()):
            excluded.append(stem)
            continue
        else:
            label = "other"
        path = training / (stem + ".npz")
        features = read_features(path)
        vectors.append(pooled(features))
        labels.append(LABELS.index(label))
        fingerprint.update(stem.encode("utf-8") + b"\0" + features.astype("<f4").tobytes())

    counts = np.bincount(labels, minlength=len(LABELS))
    if not np.all(counts):
        raise ValueError(f"Baseline needs training observations for all three classes, got {counts}")
    x, y = np.stack(vectors), np.eye(len(LABELS))[labels]
    # Equal total weight per class. The intercept is never regularized.
    weights = len(x) / (len(LABELS) * counts[labels])
    mean = np.average(x, axis=0, weights=weights)
    scale = np.maximum(np.sqrt(np.average((x-mean)**2, axis=0, weights=weights)), 0.05)
    bias = np.average(y, axis=0, weights=weights)
    z = ((x-mean)/scale) * np.sqrt(weights[:, None])
    centered_y = (y-bias) * np.sqrt(weights[:, None])
    if len(x) <= z.shape[1]:
        coef = z.T @ np.linalg.solve(z @ z.T + RIDGE*np.eye(len(x)), centered_y)
    else:
        coef = np.linalg.solve(z.T @ z + RIDGE*np.eye(z.shape[1]), z.T @ centered_y)
    info = {
        "method": "three equal-duration bin means, train-standardized class-balanced ridge",
        "alpha": RIDGE, "standard_deviation_floor": 0.05,
        "training_clips": dict(zip(LABELS, map(int, counts))),
        "same_noun_variants_excluded": excluded,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "ordered_training_stems_and_features_sha256": fingerprint.hexdigest(),
    }
    return (mean, scale, coef, bias), info


def baseline_prediction(features, baseline):
    mean, scale, coef, bias = baseline
    scores = ((pooled(features)-mean)/scale) @ coef + bias
    return {"label": LABELS[int(scores.argmax())],
            "nearest_target": LABELS[int(scores[:2].argmax())]}


def rollup(clips, column):
    labeled = [r for r in clips if r["expected"] is not None]
    positives = [r for r in labeled if r["cohort"] == "target"]
    negatives = [r for r in labeled if r["cohort"] == "other_location_question"]
    confusion = {a: {b: 0 for b in LABELS} for a in LABELS}
    for r in labeled:
        confusion[r["expected"]][r[column]["label"]] += 1
    forced = [r for r in positives if r[column]["nearest_target"] in LABELS[:2]]
    def correct(rows):
        return {"correct": sum(r["expected"] == r[column]["label"] for r in rows),
                "total": len(rows)}
    return {
        "confusion_actual_rows_predicted_columns": confusion,
        "all_labeled": correct(labeled), "target_questions": correct(positives),
        "other_location_questions": correct(negatives),
        "per_label": {label: correct([r for r in labeled if r["expected"] == label])
                      for label in LABELS},
        "forced_two_way_on_targets_only": {
            "correct": sum(r[column]["nearest_target"] == r["expected"] for r in forced),
            "available": len(forced), "attempted": len(positives),
        },
        "same_noun_shorter_unscored": len(clips)-len(labeled),
    }


def evaluate(training, validation, model_path, manifest):
    from location_model import classify, load_model

    if training.resolve() == validation.resolve():
        raise ValueError("Training and validation must be separate directories")
    baseline, baseline_info = fit_baseline(training, manifest)
    model = load_model(model_path)
    clips = []
    for sentence in (*TARGETS, *NEGATIVE_IDS, *CONTRAST_IDS):
        if sentence in TARGETS:
            expected, cohort = TARGETS[sentence][0], "target"
        elif sentence in NEGATIVE_IDS:
            expected, cohort = "other", "other_location_question"
        else:
            expected, cohort = None, "same_noun_shorter_unscored"
        for recording in VALIDATION_RECORDINGS:
            stem = f"NIA_SL_SEN{sentence}_REAL{recording}_F"
            x = read_features(validation / (stem + ".npz"))
            prediction = classify(x, model)
            label, nearest = prediction["label"], prediction.get("nearest_target")
            if label not in LABELS or nearest not in (*LABELS[:2], None):
                raise ValueError(f"Unexpected model result for {stem}: {label}, {nearest}")
            clips.append({"stem": stem, "cohort": cohort, "expected": expected,
                          "model": {"label": label, "nearest_target": nearest},
                          "baseline": baseline_prediction(x, baseline)})
    return {
        "feature_inputs": "whole clips at 10 fps, no label-based cropping",
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "baseline_fit": baseline_info,
        "scores": {method: rollup(clips, method) for method in ("model", "baseline")},
        "clips": clips,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "validation", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Default is <training>/manifest.json")
    args = parser.parse_args()
    result = evaluate(args.training, args.validation, args.model,
                      args.manifest or args.training / "manifest.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
