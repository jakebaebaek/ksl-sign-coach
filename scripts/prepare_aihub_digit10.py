"""Read exact AI Hub 103 digit clips and prepare local MediaPipe observations."""

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from zipfile import ZipFile

import cv2
import mediapipe as mp


TASK_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
PARTITIONS = {
    "train": ("1.Training", "06", ("16", "17"), 21596278934,
              "c8878a42f6bc4ae94dc0293045eb91a9c297257ece6dbc65d040d065873f55e2"),
    "test": ("2.Validation", "01", ("18", "19"), 22443361135,
             "1d0874d0f63acd7c42a9c1fe762c4f951b92ff526ca02e6596e50324ef84fbe3"),
}
DIGITS = tuple(str(digit) for digit in range(1, 11))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate_names(groups, digits):
    return {
        f"NIA_SL_FS{800 + int(digit):04d}_CROWD{group}_F.mp4": (group, digit)
        for group in groups for digit in digits
    }


def read_label_intervals(label_path, targets):
    intervals = {}
    with ZipFile(label_path) as archive:
        for entry in archive.infolist():
            if not entry.filename.endswith(".json"):
                continue
            if entry.file_size > 1024 * 1024:
                raise ValueError(f"Unexpected label member size: {entry.filename}")
            document = json.loads(archive.read(entry))
            name = document["metaData"]["name"]
            if name not in targets:
                continue
            if name in intervals:
                raise ValueError(f"Duplicate label for {name}")
            segments = document["data"]
            _, digit = targets[name]
            if len(segments) != 1 or [a["name"] for a in segments[0]["attributes"]] != [digit]:
                raise ValueError(f"Expected a single exact {digit} label: {name}")
            start = float(segments[0]["start"]) * 1000
            end = float(segments[0]["end"]) * 1000
            duration = float(document["metaData"]["duration"]) * 1000
            if not all(map(math.isfinite, (start, end, duration))) or not 0 <= start < end <= duration:
                raise ValueError(f"Invalid label times: {name}")
            intervals[name] = (start, end, duration)
    if intervals.keys() != targets.keys():
        raise ValueError("One or more target clips lack a matching label.")
    return intervals


def match_video_members(archive, targets):
    matched = {}
    for member in archive.infolist():
        basename = PurePosixPath(member.filename.replace("\\", "/")).name
        canonical = re.sub(r"_F_\.mp4$", "_F.mp4", basename)
        if canonical not in targets:
            continue
        if canonical in matched or member.flag_bits & 1:
            raise ValueError(f"Ambiguous or encrypted target clip: {canonical}")
        if not 0 < member.file_size <= 64 * 1024 * 1024:
            raise ValueError(f"Unexpected target clip size: {canonical}")
        matched[canonical] = member
    if matched.keys() != targets.keys():
        raise ValueError("One or more label names lack a matching video member.")
    return matched


def observe_video(path, options, start_ms, end_ms):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Cannot open {path.name}")
        fps = video.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid video FPS in {path.name}")
        frames = []
        dimensions = None
        previous_pts = -1.0
        frame_index = 0
        next_sample_ms = start_ms
        last_sample_ms = -1.0
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, image = video.read()
                if not ok:
                    break
                pts_ms = video.get(cv2.CAP_PROP_POS_MSEC)
                if not math.isfinite(pts_ms) or pts_ms < 0 or pts_ms <= previous_pts:
                    raise ValueError(f"Unusable frame timestamp in {path.name} at frame {frame_index}")
                previous_pts = pts_ms
                frame_index += 1
                if pts_ms >= end_ms:
                    break
                if pts_ms + 0.001 < next_sample_ms:
                    continue
                height, width = image.shape[:2]
                if dimensions is not None and dimensions != (width, height):
                    raise ValueError(f"Video size changed in {path.name}")
                dimensions = (width, height)
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                                   round(pts_ms))
                hands = []
                for points, categories in zip(result.hand_landmarks, result.handedness, strict=True):
                    landmarks = [{"x": p.x, "y": p.y, "z": p.z} for p in points]
                    if len(landmarks) != 21 or not all(math.isfinite(v) for p in landmarks for v in p.values()):
                        raise ValueError(f"Invalid detector coordinates in {path.name}")
                    category = categories[0]
                    hands.append({"handedness": category.category_name, "handednessScore": category.score,
                                  "landmarks": landmarks})
                frames.append({"timestampMs": pts_ms, "frameIndex": frame_index - 1, "hands": hands})
                last_sample_ms = pts_ms
                next_sample_ms = pts_ms + 100 - min(500 / fps, 20)
        if not frames or previous_pts + 1000 / fps < end_ms:
            raise ValueError(f"Decoding failed to cover the labelled interval in {path.name}")
        if frames[0]["timestampMs"] > start_ms + 100 or last_sample_ms < end_ms - 150:
            raise ValueError(f"Insufficient sampling of labelled interval in {path.name}")
        return (*dimensions, fps, frames)
    finally:
        video.release()


def prepare(args):
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    if sha256(args.model) != TASK_SHA256:
        raise ValueError("Detector asset does not match the current website.")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=args.model.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )
    args.output.mkdir(parents=True)
    clips, partitions = [], []
    for split in args.splits:
        folder, file_no, groups, archive_size, expected_label_sha = PARTITIONS[split]
        partition = args.dataset / folder
        videos = partition / f"[원천]{file_no}_crowd_video.zip"
        labels = partition / "[라벨]01_crowd_morpheme.zip"
        if videos.stat().st_size != archive_size or sha256(labels) != expected_label_sha:
            raise ValueError(f"Archive provenance differs from previously verified AI Hub 103 {split} sources.")
        targets = candidate_names(groups, args.digits)
        intervals = read_label_intervals(labels, targets)
        with ZipFile(videos) as archive, tempfile.TemporaryDirectory(dir=args.output) as staging:
            members = match_video_members(archive, targets)
            for name, (group, digit) in targets.items():
                entry = members[name]
                local_clip = Path(staging) / name
                try:
                    with archive.open(entry) as source, local_clip.open("xb") as output:
                        shutil.copyfileobj(source, output, length=1024 * 1024)
                    if local_clip.stat().st_size != entry.file_size:
                        raise ValueError(f"Selected video size mismatch: {name}")
                    start_ms, end_ms, duration_ms = intervals[name]
                    width, height, fps, frames = observe_video(local_clip, options, start_ms, end_ms)
                    clip_sha = sha256(local_clip)
                finally:
                    local_clip.unlink(missing_ok=True)
                counts = Counter(len(frame["hands"]) for frame in frames)
                records = {str(size): counts[size] for size in range(3)}
                clips.append(dict(id=Path(name).stem, group=group, split=split, label=digit,
                                  width=width, height=height, fps=fps, startMs=start_ms, endMs=end_ms,
                                  durationMs=duration_ms, frames=frames, videoSha256=clip_sha,
                                  archiveMemberCrc32=f"{entry.CRC:08x}", detectedHandCounts=records))
                print(json.dumps({"split": split, "group": group, "label": digit, "handCounts": records}),
                      flush=True)
        partitions.append({"split": split, "videoArchiveBytes": archive_size,
                           "labelArchiveSha256": expected_label_sha, "groups": groups})
    if len({clip["videoSha256"] for clip in clips}) != len(clips):
        raise ValueError("Duplicate source video bytes among selected clips.")
    source = {"dataset": "AI Hub 103 CROWD", "partitions": partitions}
    extractor = {"package": "mediapipe", "pythonVersion": importlib.metadata.version("mediapipe"),
                 "opencvVersion": cv2.__version__, "modelSha256": TASK_SHA256, "numHands": 2,
                 "runningMode": "VIDEO", "requestedSampleHz": 10,
                 "timeSource": "OpenCV presentation timestamps within original label interval"}
    observations = {"source": source, "extractor": extractor, "clips": clips}
    summary = {"source": source, "extractor": extractor, "clipCount": len(clips), "clips": [
        {key: clip[key] for key in ("id", "group", "split", "label", "width", "height", "fps",
                                   "startMs", "endMs", "durationMs", "detectedHandCounts")}
        for clip in clips
    ]}
    for name, data in (("ai_hub_observations.json", observations), ("extraction_summary.json", summary)):
        with (args.output / name).open("x", encoding="utf-8") as output:
            json.dump(data, output, ensure_ascii=False, allow_nan=False, indent=2 if data is summary else None)
    print(f"Completed {len(clips)} selected clips in {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--digits", nargs="+", choices=DIGITS, default=DIGITS)
    parser.add_argument("--splits", nargs="+", choices=PARTITIONS, default=tuple(PARTITIONS))
    prepare(parser.parse_args())
