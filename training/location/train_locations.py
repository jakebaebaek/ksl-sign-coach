"""Fit a five-gloss frame classifier from official Training keypoints only."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from location_model import GLOSSES, VERSION, aligned_scores, describe, posteriors


def samples(features, times, segments):
    valid = (features[:, 96:98] > .5).all(axis=1)
    f = describe(features)
    inside = np.zeros(len(f), dtype=bool)
    output = []
    for segment in segments:
        start, end = segment["start"], segment["end"]
        inside |= (times >= start-.15) & (times <= end+.15)
        margin = min(.09, .09*(end-start))
        frames = np.flatnonzero(valid & (times >= start+margin) & (times <= end-margin))
        if not frames.size:
            continue
        frames = frames[np.linspace(0, len(frames)-1, min(13, len(frames))).round().astype(int)]
        gloss = segment["gloss"]
        output.append((f[frames], GLOSSES.index(gloss) if gloss in GLOSSES else 0))
    rest = np.flatnonzero(valid & ~inside)
    if len(rest):
        output.append((f[rest[np.linspace(0, len(rest)-1, min(5, len(rest))).round().astype(int)]], 0))
    return output


def train(source, destination, report):
    torch.set_num_threads(2)
    torch.manual_seed(821)
    rng = np.random.default_rng(821)
    manifest = json.loads((source/"manifest.json").read_text(encoding="utf-8"))
    batches, calibration = [], []
    usage = {}
    recording_counts = [set() for _ in GLOSSES]
    for stem, segments in sorted(manifest.items()):
        if "_REAL17_" in stem or "_REAL18_" in stem:
            raise ValueError(f"Unexpected evaluation group: {stem}")
        with np.load(source/(stem+".npz"), allow_pickle=False) as clip:
            f, t = clip["features"], clip["times"]
        sid = stem.split("_")[2]
        # Keep all angles and realizations of a sentence on the same side.
        # Calibrate rejection on other-location/non-target examples only.
        related = any(s["gloss"] in GLOSSES[1:3] for s in segments)
        bucket = int.from_bytes(hashlib.sha256(sid.encode()).digest()[:2], "big") % 4
        if not related and bucket == 0:
            calibration.append((stem, f))
            usage[stem] = "calibration"
            continue
        parts = samples(f, t, segments)
        if not parts:
            continue
        batches.extend(parts)
        for _, cls in parts:
            recording_counts[cls].add(stem)
        usage[stem] = "fit"
    x = np.concatenate([b[0] for b in batches])
    y = np.concatenate([np.full(len(b), cls, dtype=np.int64) for b,cls in batches])
    groups = [np.flatnonzero(y==i) for i in range(len(GLOSSES))]
    if any(not len(g) for g in groups) or not calibration:
        raise ValueError(f"Insufficient real Training support: {[len(g) for g in groups]}, calibration {len(calibration)}")
    mean, scale = x.mean(0), np.maximum(x.std(0), .20)
    x = torch.from_numpy(np.clip((x-mean)/scale, -5, 5))
    y_tensor = torch.from_numpy(y)
    network = nn.Sequential(nn.Linear(x.shape[1], 48), nn.ReLU(), nn.Dropout(.18), nn.Linear(48, 5))
    opt = torch.optim.AdamW(network.parameters(), lr=.002, weight_decay=.015)
    for _ in range(420):
        ids = np.concatenate([rng.choice(g, 32) for g in groups])
        inputs = x[ids] + torch.randn_like(x[ids])*.06
        opt.zero_grad()
        loss = nn.functional.cross_entropy(network(inputs), y_tensor[ids], label_smoothing=.06)
        loss.backward()
        opt.step()
    model = {"version":np.array(VERSION), "mean":mean, "scale":scale,
             "threshold":np.float32(.39), "margin":np.float32(.035), "token_floor":np.float32(.16)}
    for prefix, layer in (("1",network[0]),("2",network[3])):
        model["w"+prefix] = layer.weight.detach().numpy()
        model["b"+prefix] = layer.bias.detach().numpy()
    cal_scores = []
    for _, f in calibration:
        scores = aligned_scores(posteriors(f, model))
        cal_scores.append(max(x[0] for x in scores))
    # Conservative Training-only empirical rejection cutoff, capped below 1.
    model["threshold"] = np.float32(max(.39,min(.98,np.quantile(cal_scores, .90))))
    with destination.open("wb") as out:
        np.savez_compressed(out, **model)
    audit = {"version":VERSION, "seed":821,"train_sources":usage,
             "clip_counts":dict(Counter(usage.values())),
             "supervised_frames_by_gloss":dict(zip(GLOSSES,[len(g) for g in groups])),
             "recordings_by_gloss":dict(zip(GLOSSES,[len(g) for g in recording_counts])),
             "parameters":sum(p.numel() for p in network.parameters()),
             "threshold":float(model["threshold"]),"calibration_scores":cal_scores,
             "artifact_sha256":hashlib.sha256(destination.read_bytes()).hexdigest()}
    report.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(audit["clip_counts"], audit["recordings_by_gloss"], audit["parameters"], audit["threshold"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    train(args.training, args.model, args.report)
