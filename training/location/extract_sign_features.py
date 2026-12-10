"""Extract shoulder-relative upper-body and hand motion from an unmirrored clip.

Output has 104 float32 features per sampled frame. The first 96 values are
interleaved x,y for left/right shoulders, elbows and wrists (in that order),
then all 21 anatomical left-hand and 21 anatomical right-hand landmarks in
MediaPipe order. The final eight values mark the six pose points and the two
hands as detected. The origin is the shoulder midpoint. One unit is the
distance between the shoulders in image pixels. Positive x/y means right/down
in the camera image. Missing parts are zero, as is a frame without both anchors.
"""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HolisticLandmarker, HolisticLandmarkerOptions, RunningMode


FEATURE_DIM = 104
POSE_IDS = (11, 12, 13, 14, 15, 16)


def frame_features(result, width, height):
    output = np.zeros(FEATURE_DIM, dtype=np.float32)
    if len(result.pose_landmarks) <= max(POSE_IDS):
        return output
    xy = output[:96].reshape(48, 2)
    masks = output[96:]
    for i, key in enumerate(POSE_IDS):
        p = result.pose_landmarks[key]
        if p.visibility is not None and p.visibility < 0.5:
            continue
        if np.isfinite(p.x) and np.isfinite(p.y):
            xy[i] = (p.x * width, p.y * height)
            masks[i] = 1
    if not masks[:2].all():
        output.fill(0)
        return output
    center = (xy[0] + xy[1]) / 2
    scale = np.linalg.norm(xy[0] - xy[1])
    if scale < 4:
        output.fill(0)
        return output
    valid_pose = masks[:6].astype(bool)
    xy[:6][valid_pose] = (xy[:6][valid_pose] - center) / scale
    for side, hand in enumerate((result.left_hand_landmarks, result.right_hand_landmarks)):
        if len(hand) == 21:
            pixels = np.array([(p.x * width, p.y * height) for p in hand], dtype=np.float32)
            if np.isfinite(pixels).all():
                first = 6 + side * 21
                xy[first:first+21] = (pixels - center) / scale
                masks[6 + side] = 1
    return output


def extract_clip(path, model_path, sample_fps=10.0):
    """Return timestamps in seconds (N,) and body-relative features (N,104)."""
    if not np.isfinite(sample_fps) or not 0 < sample_fps <= 120:
        raise ValueError("sample_fps must be between 0 (exclusive) and 120")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError(f"Could not decode {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid source frame rate for {path}: {fps}")
        options = HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
            running_mode=RunningMode.VIDEO,
        )
        times, features = [], []
        frame = 0
        last_time = -1
        next_sample = 0.0
        # A fresh tracking state per clip prevents leakage between recordings.
        with HolisticLandmarker.create_from_options(options) as detector:
            while cap.grab():
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not np.isfinite(t) or t < 0 or t <= last_time:
                    t = max(frame / fps, last_time + 1 / fps)
                last_time = t
                frame += 1
                if t + 1e-6 < next_sample:
                    continue
                next_sample = (np.floor(t * sample_fps + 1e-6) + 1) / sample_fps
                ok, bgr = cap.retrieve()
                if not ok:
                    raise OSError(f"Could not decode frame {frame - 1} of {path}")
                h, w = bgr.shape[:2]
                if max(w, h) > 960:
                    ratio = 960 / max(w, h)
                    bgr = cv2.resize(bgr, (round(w*ratio), round(h*ratio)), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(img, round(t * 1000))
                times.append(t)
                features.append(frame_features(result, w, h))
        if not times:
            raise ValueError(f"No frames in {path}")
        return np.asarray(times, dtype=np.float32), np.stack(features)
    finally:
        cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--model", required=True, type=Path, help="MediaPipe holistic_landmarker.task")
    parser.add_argument("--output", required=True, type=Path, help="NPZ destination")
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()
    seconds, vectors = extract_clip(args.clip, args.model, args.fps)
    with args.output.open("wb") as f:
        np.savez_compressed(f, times=seconds, features=vectors)
    print(f"{len(seconds)} frames, {vectors.shape[1]} features/frame, "
          f"visible left/right hands: {vectors[:, -2:].mean(axis=0).round(2).tolist()}")
