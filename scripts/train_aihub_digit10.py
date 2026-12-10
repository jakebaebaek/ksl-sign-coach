"""Fit and compare a local 1-10 pilot with the supplied AI Hub 103 split.

Only the Training clips affect fitting. Report counts per clip as the primary
outcome; individual frames from the same performance are correlated.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from train_digit10_baseline import CONFIG, INPUT_SPEC, LABELS, features, fit_linear, number, require, sha, write_json

DISPLAY_MIN_SCORE = 0.6
DISPLAY_REPEATS = 3
ROOT = Path(__file__).resolve().parents[1]


def get_hand(hands, selection):
    if len(hands) == 1 and selection != "right-only":
        return hands[0]
    if selection == "right-only" or (len(hands) == 2 and selection == "right-if-two"):
        right = [hand for hand in hands if str(hand.get("handedness", "")).lower() == "right"]
        return right[0] if len(right) == 1 else None
    return None


def observations(path, selection):
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(payload.get("clips"), list) and payload["clips"], "No clips")
    clips = {"train": [], "test": []}
    groups = {"train": set(), "test": set()}
    seen_ids, seen_hashes = set(), set()
    sha_count = 0

    for clip in payload["clips"]:
        key, group, split, label = (clip[field] for field in ("id", "group", "split", "label"))
        require(isinstance(key, str) and key.strip() and key not in seen_ids, "Duplicate or empty clip ID")
        require(type(group) in (str, int) and str(group).strip(), f"Missing group: {key}")
        require(split in clips and label in LABELS, f"Invalid split or label: {key}")
        seen_ids.add(key)
        groups[split].add(str(group))
        source_hash = clip.get("videoSha256")
        if source_hash is not None:
            require(isinstance(source_hash, str) and re.fullmatch(r"[0-9a-f]{64}", source_hash)
                    and source_hash not in seen_hashes, f"Invalid or repeated source SHA256: {key}")
            seen_hashes.add(source_hash)
            sha_count += 1

        width, height = clip["width"], clip["height"]
        start, end = clip["startMs"], clip["endMs"]
        require(type(width) is int and type(height) is int and min(width, height) > 0,
                f"Invalid dimensions: {key}")
        require(number(start) and number(end) and 0 <= start < end, f"Invalid label interval: {key}")
        require(isinstance(clip["frames"], list), f"Invalid observations: {key}")
        samples, hand_counts = [], Counter()
        last_time = -1
        for frame in clip["frames"]:
            timestamp, hands = frame["timestampMs"], frame["hands"]
            require(number(timestamp) and start <= timestamp < end and timestamp > last_time,
                    f"Out-of-range or unordered frame timestamp: {key}")
            require(isinstance(hands, list) and len(hands) <= 2 and all(isinstance(hand, dict) for hand in hands),
                    f"Invalid hand detections: {key}")
            last_time = timestamp
            hand_counts[len(hands)] += 1
            hand = get_hand(hands, selection)
            samples.append(features(hand["landmarks"], width, height) if hand is not None else None)
        clips[split].append({"id": key, "label": label, "samples": samples, "handCounts": hand_counts})

    require(not (groups["train"] & groups["test"]), "Training and Validation group overlap")
    require(all({clip["label"] for clip in clips[split]} == set(LABELS) for split in clips),
            "Both official datasets must contain all ten digit labels")
    return clips, {"uniqueClips": len(seen_ids), "contentHashesChecked": sha_count,
                   "groupCount": {split: len(ids) for split, ids in groups.items()},
                   "crossSplitGroupsOverlap": False, "uniquePeopleVerified": False}


def coverage(clips):
    by_class = {label: Counter(clips=0, usableClips=0, samples=0, zeroHand=0, oneHand=0,
                               twoHands=0, usableSamples=0) for label in LABELS}
    for clip in clips:
        counts = by_class[clip["label"]]
        valid_count = sum(sample is not None for sample in clip["samples"])
        counts.update(clips=1, usableClips=int(valid_count > 0), samples=len(clip["samples"]),
                      zeroHand=clip["handCounts"][0], oneHand=clip["handCounts"][1],
                      twoHands=clip["handCounts"][2], usableSamples=valid_count)
    total = Counter()
    for counts in by_class.values():
        total.update(counts)
    return {"total": dict(total), "byDigit": {label: dict(counts) for label, counts in by_class.items()}}


def linear_scores(weights, bias):
    def score(inputs):
        logits = inputs @ weights.T + bias
        winners = logits.argmax(axis=1)
        shifted = logits - logits.max(axis=1, keepdims=True)
        return winners, 1 / np.exp(shifted).sum(axis=1)
    return score


def compare(clips, score, threshold):
    """Replay the app's display logic, retaining non-detections in every denominator."""
    confusion = np.zeros((len(LABELS), len(LABELS) + 1), dtype=int)
    results = Counter(clips=0, rawCovered=0, rawCorrect=0, rawWrong=0, rawTie=0, rawNoInputs=0,
                      frames=0, inputFrames=0, correctInputFrames=0,
                      displayOnlyCorrect=0, displayOnlyIncorrect=0, displayMixed=0, displayBlank=0)
    by_digit = {label: dict(results) for label in LABELS}
    for clip in clips:
        label = clip["label"]
        target = LABELS.index(label)
        samples = clip["samples"]
        valid = [sample for sample in samples if sample is not None]
        predictions, confidence = score(np.stack(valid)) if valid else ([], [])
        counts = Counter(int(prediction) for prediction in predictions)
        leaders = [digit for digit, count in counts.items() if count == max(counts.values())]
        winner = leaders[0] if len(leaders) == 1 else None
        confusion[target, len(LABELS) if winner is None else winner] += 1

        shown = set()
        if threshold is not None:
            scores = iter(zip(predictions, confidence))
            previous, repeats = None, 0
            for sample in samples:
                digit = None
                if sample is not None:
                    prediction, probability = next(scores)
                    if probability >= threshold:
                        digit = int(prediction)
                repeats = repeats + 1 if digit == previous else 1
                previous = digit
                if digit is not None and repeats >= DISPLAY_REPEATS:
                    shown.add(digit)

        row = dict(clips=1, rawCovered=int(winner is not None), rawCorrect=int(winner == target),
                   rawWrong=int(winner is not None and winner != target), rawTie=int(len(leaders) > 1),
                   rawNoInputs=int(not valid), frames=len(samples), inputFrames=len(valid),
                   correctInputFrames=counts[target])
        if threshold is not None:
            row.update(displayOnlyCorrect=int(shown == {target}),
                       displayOnlyIncorrect=int(bool(shown) and target not in shown),
                       displayMixed=int(target in shown and len(shown) > 1),
                       displayBlank=int(not shown))
        results.update(row)
        for key, value in row.items():
            by_digit[label][key] += value

    if threshold is None:
        results = {key: value for key, value in results.items() if not key.startswith("display")}
        by_digit = {label: {key: value for key, value in row.items() if not key.startswith("display")}
                    for label, row in by_digit.items()}
    return {"overall": dict(results), "byDigit": by_digit,
            "rawClipConfusionColumns": [*LABELS, "no-unique-winner"],
            "rawClipConfusion": confusion.tolist(), "displayGateApplied": threshold is not None}


def run(args):
    require(not args.output.resolve().is_relative_to(ROOT / "dist"), "Use a non-deploy output directory")
    require(not args.output.exists() or (args.output.is_dir() and not any(args.output.iterdir())),
            "Output directory must be new or empty")
    clips, identity = observations(args.observations, args.hand_selection)
    input_hash = sha(args.observations)
    train = clips["train"]
    review_hash = None
    if args.training_review is not None:
        review = json.loads(args.training_review.read_text(encoding="utf-8-sig"))
        require(review.get("observationsSha256") == input_hash, "Review must match observations SHA256")
        included = review.get("includeTrainingClips")
        require(isinstance(included, list) and all(isinstance(key, str) for key in included),
                "Review must list Training clip IDs")
        require(len(set(included)) == len(included) and set(included) <= {clip["id"] for clip in train},
                "Review contains duplicate or non-Training IDs")
        train = [clip for clip in train if clip["id"] in included]
        review_hash = sha(args.training_review)

    old = json.loads(args.current_model.read_text(encoding="utf-8-sig"))
    weights, bias = np.asarray(old["weights"]), np.asarray(old["bias"])
    require(old["labels"] == LABELS and old["inputSpec"] == INPUT_SPEC
            and weights.shape == (10, 210) and bias.shape == (10,)
            and np.isfinite(weights).all() and np.isfinite(bias).all(), "Incompatible current model")
    train_coverage = coverage(train)
    missing = [digit for digit, counts in train_coverage["byDigit"].items() if not counts["usableClips"]]

    report = {
        "scope": "AI Hub 103 CROWD; official Training06 / Validation01 subset",
        "experimental": True, "deployable": False,
        "labels": LABELS, "otherClassPresent": False, "iPhoneMeasured": False,
        "javascriptDetectorParityMeasured": False,
        "testUsedForFittingOrTuning": False,
        "labelEvidence": "AI Hub temporal annotation; no independent linguistic certification",
        "observationsSha256": input_hash, "trainingReviewSha256": review_hash,
        "currentModelSha256": sha(args.current_model),
        "trainerSha256": sha(__file__), "sharedBaselineTrainerSha256": sha(Path(__file__).with_name("train_digit10_baseline.py")),
        "handSelection": args.hand_selection, "replaysLiveHandCountGate": args.hand_selection == "strict",
        "secondaryDiagnostic": args.hand_selection == "right-only",
        "metric": "Raw clip prediction is the unique most frequent frame winner; non-covered clips are retained.",
        "displayRule": {"score": DISPLAY_MIN_SCORE, "streak": DISPLAY_REPEATS,
                        "method": "A wrong label appearing at any time in the sampled interval counts against it."},
        "identityChecks": identity, "train": train_coverage, "test": coverage(clips["test"]),
        "trainingClipCountExcludedByReview": len(clips["train"]) - len(train),
        "missingTrainingClasses": missing,
        "fitStatus": "skipped-missing-usable-classes" if missing else "completed",
        "models": {},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    if not missing:
        vectors, targets = [], []
        for clip in train:
            for sample in clip["samples"]:
                if sample is not None:
                    vectors.append(sample)
                    targets.append(LABELS.index(clip["label"]))
        x, y = np.stack(vectors), np.asarray(targets)
        prototypes = np.stack([x[y == digit].mean(axis=0) for digit in range(10)])
        started = time.perf_counter()
        model, losses = fit_linear(x, y)
        elapsed = time.perf_counter() - started
        new_weights = model.weight.detach().numpy()
        new_bias = model.bias.detach().numpy()
        checkpoint = args.output / "aihub_digit10_experimental.pt"
        export = args.output / "aihub_digit10_experimental.json"
        torch.save(model.state_dict(), checkpoint)
        write_json(export, {"experimental": True, "deployable": False, "labels": LABELS,
                            "weights": new_weights.tolist(), "bias": new_bias.tolist(),
                            "inputSpec": INPUT_SPEC, "otherClassPresent": False, "threshold": None,
                            "source": "AI Hub 103 CROWD Training06 experimental subset",
                            "handSelection": args.hand_selection})
        saved = json.loads(export.read_text(encoding="utf-8"))
        reloaded = torch.load(checkpoint, weights_only=True, map_location="cpu")
        require(np.array_equal(saved["weights"], reloaded["weight"].numpy()) and
                np.array_equal(saved["bias"], reloaded["bias"].numpy()), "Export/checkpoint mismatch")
        new_scores = linear_scores(np.asarray(saved["weights"]), np.asarray(saved["bias"]))
        with torch.no_grad():
            trained_logits = model(torch.tensor(x, dtype=torch.float32)).numpy()
        require(np.array_equal(trained_logits.argmax(axis=1), new_scores(x)[0]) and
                np.allclose(trained_logits, x @ new_weights.T + new_bias, atol=2e-5, rtol=2e-5),
                "Export and PyTorch output mismatch")
        report["fit"] = {"seconds": elapsed, "parameters": int(new_weights.size + new_bias.size), **losses,
                         "config": {k: v for k, v in CONFIG.items() if k != "temporalBoundarySeconds"},
                         "exportParityTrainCoordinates": len(x), "exportParityPassed": True}
        report["artifacts"] = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in (checkpoint, export)}

        def centroid_score(inputs):
            return ((inputs[:, None] - prototypes[None]) ** 2).sum(axis=2).argmin(axis=1), None

        report["models"]["nearestCentroid"] = compare(clips["test"], centroid_score, None)
        report["models"]["aihubLinear"] = compare(clips["test"], new_scores, DISPLAY_MIN_SCORE)
    report["models"]["currentPersonalLinear"] = compare(clips["test"], linear_scores(weights, bias), DISPLAY_MIN_SCORE)
    write_json(args.output / "training_report.json", report)
    print(json.dumps({"fitStatus": report["fitStatus"], "missingTrainingClasses": missing,
                      "coverage": {split: report[split]["total"] for split in clips},
                      "models": {name: values["overall"] for name, values in report["models"].items()}}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--current-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-review", type=Path)
    parser.add_argument("--hand-selection", choices=("strict", "right-if-two", "right-only"), default="strict")
    run(parser.parse_args())
