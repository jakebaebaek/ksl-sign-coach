"""Local recognition of two isolated KSL question patterns, sampled at 10 Hz."""
import argparse
import json
from pathlib import Path

import numpy as np


GLOSSES = ("기타", "화장실", "안내소", "곳", "무엇")
LABELS = ("toilet", "information")
KOREAN = {"toilet": "화장실이 어디예요?", "information": "안내소가 어디예요?", "other": "다른 표현 또는 판단 보류"}
VERSION = "ksl-loc-104-10hz-v1"


def describe(frames):
    f = np.asarray(frames, dtype=np.float32)
    if f.ndim != 2 or f.shape[1] != 104 or not np.isfinite(f).all() or len(f) == 0:
        raise ValueError("Expected a nonempty finite 10 Hz sequence with 104 columns.")
    points = f[:, :96].reshape(-1, 48, 2)
    masks = f[:, 96:104] > 0.5
    # The two detectors can disagree on the wrist. Use pose wrists for placement,
    # hand-local coordinates for shape and shrink discontinuities across dropout.
    arms = np.clip(points[:, 2:6], -3.0, 3.0) * masks[:, 2:6, None]
    features = [arms.reshape(len(f), -1)]
    for offset, side in ((6, 0), (27, 1)):
        h = points[:, offset:offset+21]
        origin = h[:, :1]
        palm = np.linalg.norm(h[:, 9] - origin[:, 0], axis=1)
        seen = np.any(h != 0, axis=2)
        valid = masks[:, 6+side] & seen[:, 0] & seen[:, 9] & (palm > 0.035)
        shape = (h - origin) / np.maximum(palm[:, None, None], 0.035)
        finger_ids = [4,5,8,9,12,13,16,17,20]
        selected = (np.clip(shape[:, finger_ids], -3.0, 3.0)
                    * valid[:, None, None] * seen[:, finger_ids, None])
        features.extend([selected.reshape(len(f), -1), valid[:, None].astype(np.float32)])
    # Displacement at 0.2 s; do not invent motion over missing pose detections.
    prior = np.maximum(np.arange(len(f))-2, 0)
    velocity = np.clip(arms - arms[prior], -1.5, 1.5) * (masks[:, 2:6] & masks[prior, 2:6])[:, :, None]
    features.extend([velocity.reshape(len(f), -1), masks[:, 2:6].astype(np.float32)])
    return np.concatenate(features, axis=1).astype(np.float32)


def load_model(path):
    with np.load(path, allow_pickle=False) as archive:
        model = {key: archive[key] for key in archive.files}
    if str(model["version"]) != VERSION:
        raise ValueError("Incompatible location model.")
    return model


def posteriors(frames, model):
    x = np.clip((describe(frames) - model["mean"]) / model["scale"], -5, 5)
    hidden = np.maximum(x @ model["w1"].T + model["b1"], 0)
    logits = hidden @ model["w2"].T + model["b2"]
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def aligned_scores(p):
    # Search for three non-overlapping short windows in the annotated order.
    # Windows are pieces of a sign, rather than a forced duration for the sign.
    logp = np.log(np.maximum(p, 1e-7))
    def windows(column, width):
        return np.convolve(logp[:, column], np.ones(width)/width, mode="valid")
    place, question = windows(3, 2), windows(4, 3)
    results = []
    for col in (1, 2):
        noun = windows(col, 3)
        best, path = -np.inf, None
        for j in range(3, len(place)):
            lo, hi = max(0, j-25), j-2
            qs, qe = j+2, min(j+22, len(question))
            if qe <= qs:
                continue
            i = lo + int(np.argmax(noun[lo:hi]))
            k = qs + int(np.argmax(question[qs:qe]))
            parts = np.exp([noun[i], place[j], question[k]])
            # Noun is decisive; both question components must still contribute.
            score = float(np.exp(.5*noun[i] + .22*place[j] + .28*question[k]))
            if score > best:
                best, path = score, ([int(i), int(j), int(k)], parts.tolist())
        results.append((max(0.0, best), path))
    return results


def classify(features, model):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 104 or not np.isfinite(features).all():
        raise ValueError("Expected finite features of shape [time, 104].")
    if len(features) < 8 or (features[:, 96:98] > .5).all(axis=1).mean() < .5 or (features[:, -2:] > .5).any(axis=1).sum() < 5:
        return {"label":"other", "text":KOREAN["other"], "reason":"insufficient_landmarks"}
    scores = aligned_scores(posteriors(features, model))
    winner = int(np.argmax([entry[0] for entry in scores]))
    best, path = scores[winner]
    second = scores[1-winner][0]
    passes = (path is not None and best >= float(model["threshold"]) and
              best-second >= float(model["margin"]) and min(path[1]) >= float(model["token_floor"]))
    nearest = LABELS[winner]
    label = nearest if passes else "other"
    return {"label":label, "text":KOREAN[label], "nearest_target":nearest,
            "score":round(best, 5), "other_target_score":round(second, 5),
            "window_starts_seconds":[round(n/10, 1) for n in path[0]] if path else [],
            "reason":"matched_sequence" if passes else "weak_or_ambiguous"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("location_questions.npz"))
    parser.add_argument("--landmarker", type=Path, required=True)
    args = parser.parse_args()
    from extract_sign_features import extract_clip
    _, features = extract_clip(args.video, args.landmarker, sample_fps=10.0)
    print(json.dumps(classify(features, load_model(args.model)), ensure_ascii=False))
