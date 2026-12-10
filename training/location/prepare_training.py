"""Prepare only selected front-view examples from AI Hub 103 Training keys 39583/39584.

Use CPython 3.12 and NumPy. The keypoint ZIP contains per-frame OpenPose JSONs.
Stream its central directory twice to avoid indexing millions of ZipInfo objects.
Selected members are read directly and CRC checked; no archive is unpacked.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
import zipfile
import zlib

import numpy as np


STEM = re.compile(rb"NIA_SL_SEN[0-9]{4}_REAL([0-9]{2})_F(?=[_/.])")
FRAME = re.compile(rb"_([0-9]{1,12})_keypoints\.json$", re.I)
NOUNS = {"화장실", "안내소"}
SIZES = {"keypoint": 11899472708, "morpheme": 84798396}


def check_input(path, kind):
    if path.name not in {f"01_real_sen_{kind}.zip", f"[라벨]01_real_sen_{kind}.zip"}:
        raise ValueError(f"Wrong {kind} filename: {path}")
    if any("validation" in p.lower() for p in path.parts) or path.stat().st_size != SIZES[kind]:
        raise ValueError(f"Not the official Training {kind} archive (unexpected split or size): {path}")


def keypoint_directory(file):
    # CPython handles ZIP64 EOCD records as well as classic ZIP. AI Hub files
    # are plain, single-disk ZIPs and do not have self-extracting prefixes.
    end = zipfile._EndRecData(file)
    if end is None or end[zipfile._ECD_DISK_NUMBER] or end[zipfile._ECD_DISK_START]:
        raise ValueError("Unreadable or multi-disk keypoint ZIP")
    file.seek(end[zipfile._ECD_OFFSET])
    header = struct.Struct("<4s6H3I5H2I")
    for _ in range(end[zipfile._ECD_ENTRIES_TOTAL]):
        fields = header.unpack(file.read(header.size))
        if fields[0] != b"PK\x01\x02":
            raise ValueError("Invalid ZIP central directory")
        filename = file.read(fields[10])
        extra = file.read(fields[11])
        file.read(fields[12])
        if b"_F" not in filename or not filename.endswith(b"_keypoints.json"):
            continue
        stem, frame = STEM.search(filename), FRAME.search(filename)
        if not stem or not frame:
            raise ValueError(f"Unrecognized front-view keypoint frame: {filename!r}")
        if not 1 <= int(stem[1]) <= 16:
            raise ValueError("Validation signer code in Training keypoint archive")
        yield stem[0].decode("ascii"), int(frame[1]), fields, extra, filename


def member_position(fields, extra):
    # Resolve the sentinel fields in the ZIP64 extra record, in spec order.
    raw, compressed, loc = fields[9], fields[8], fields[16]
    if 0xffffffff in (raw, compressed, loc):
        pos = 0
        while pos + 4 <= len(extra):
            field, length = struct.unpack_from("<HH", extra, pos)
            body = memoryview(extra)[pos + 4:pos + 4 + length]
            if field == 1:
                values = iter(x[0] for x in struct.iter_unpack("<Q", body[:len(body)//8*8]))
                raw, compressed, loc = (next(values) if v == 0xffffffff else v for v in (raw, compressed, loc))
                break
            pos += 4 + length
        else:
            raise ValueError("ZIP64 offsets missing")
    return loc, compressed, raw, fields[4], fields[7]


def read_frame(file, entry):
    pos, compressed, raw, method, crc, filename = entry
    if max(raw, compressed) > 256 * 1024 or method not in (0, 8):
        raise ValueError("Unexpected OpenPose member size/compression")
    file.seek(pos)
    header = file.read(30)
    if header[:4] != b"PK\x03\x04" or len(header) != 30:
        raise ValueError("Invalid local file header")
    size_name, size_extra = struct.unpack_from("<HH", header, 26)
    if file.read(size_name) != filename:
        raise ValueError("Keypoint member name mismatch")
    file.seek(size_extra, 1)
    payload = file.read(compressed)
    if method == 8:
        decoder = zlib.decompressobj(-15)
        payload = decoder.decompress(payload, raw + 1)
        if not decoder.eof:
            raise ValueError("Invalid deflated keypoint data")
    if len(payload) != raw or zlib.crc32(payload) != crc:
        raise ValueError("Keypoint CRC/size mismatch")
    return json.loads(payload)


def get_labels(path, available):
    selected, rejected = {}, {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            name = member.filename.split("/")[-1]
            if not name.endswith("_F_morpheme.json"):
                continue
            stem = name.removesuffix("_morpheme.json")
            if stem not in available:
                continue
            if stem in selected or stem in rejected or member.file_size > 256 * 1024:
                raise ValueError(f"Duplicate/oversized annotation: {name}")
            data = json.loads(archive.read(member))
            meta = data["metaData"]
            if meta["name"] != stem + ".mp4":
                raise ValueError(f"Annotation ID mismatch: {name}")
            duration = float(meta["duration"])
            spans = [{"start": float(s["start"]), "end": float(s["end"]), "gloss": a["name"].strip()}
                     for s in data["data"] for a in s["attributes"] if a.get("name", "").strip()]
            if not spans or not 0 < duration < 180 or any(
                not 0 <= s["start"] < s["end"] <= duration + 0.01 for s in spans
            ):
                rejected[stem] = "invalid annotation extent or empty label"
                continue
            selected[stem] = (spans, duration)
    return selected, rejected


def select_stems(labels):
    selected = set()
    negative_pools = defaultdict(lambda: defaultdict(list))
    for stem, (spans, _) in labels.items():
        words = [s["gloss"] for s in spans]
        num = int(stem.split("_")[2][3:])
        if (NOUNS.intersection(words) or words[-2:] == ["곳", "무엇"]
            or 454 <= num <= 459 or 1039 <= num <= 1044):
            selected.add(stem)
            continue
        bucket = "곳" if "곳" in words else "무엇" if "무엇" in words else "other"
        negative_pools[stem.split("_")[3]][bucket].append(stem)
    for buckets in negative_pools.values():
        for pool in buckets.values():
            # Stable across Python processes / physical ZIP order.
            selected.update(sorted(pool, key=lambda s: hashlib.sha256(s.encode()).digest())[:8])
    return selected


def normalize_openpose(doc):
    x = np.zeros(104, np.float32)
    people = doc.get("people")
    if isinstance(people, list):
        if len(people) != 1:
            return x
        people = people[0]
    if not isinstance(people, dict) or not people.get("pose_keypoints_2d"):
        return x
    raw_pose = np.asarray(people["pose_keypoints_2d"], np.float32).reshape(25, 3)
    pose = raw_pose[[5, 2, 6, 3, 7, 4]]
    # OpenPose and MediaPipe confidence scales differ; OpenPose confidence
    # here screens missing/low-confidence detections rather than being an input.
    valid = (pose[:, 2] >= .1) & np.isfinite(pose).all(axis=1)
    if not valid[:2].all():
        return x
    anchor = (pose[0,:2] + pose[1,:2]) / 2
    scale = np.linalg.norm(pose[0,:2] - pose[1,:2])
    if scale < 4:
        return x
    points = x[:96].reshape(48, 2)
    x[96:102] = valid
    points[:6][valid] = (pose[valid,:2] - anchor) / scale
    for i, side in enumerate(("left", "right")):
        hand_data = people.get(f"hand_{side}_keypoints_2d")
        if not hand_data:
            continue
        hand = np.asarray(hand_data, np.float32).reshape(21, 3)
        seen = (hand[:, 2] >= .05) & np.isfinite(hand).all(axis=1)
        if seen[0] and seen.sum() >= 11:
            first = 6 + 21*i
            points[first:first+21][seen] = (hand[seen,:2] - anchor) / scale
            x[102+i] = 1
    return x


def atomic_save(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            writer(out)
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def write_json(path, data):
    atomic_save(path, lambda out: out.write(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")))


def prepare(keypoints, morphemes, output):
    check_input(keypoints, "keypoint")
    check_input(morphemes, "morpheme")
    with keypoints.open("rb", buffering=4*1024**2) as file:
        ranges = {}
        for stem, index, _, _, _ in keypoint_directory(file):
            indices = ranges.setdefault(stem, [index, index, 0])
            indices[0] = min(indices[0], index)
            indices[1] = max(indices[1], index)
            indices[2] += 1
        print(f"Found front views of {len(ranges)} recordings", flush=True)
        labels, rejected = get_labels(morphemes, ranges)
        selected = select_stems(labels)
        if not selected:
            raise ValueError("No front-view keypoint/label matches")
        # A missing leading frame never resets an individual clip's clock.
        # Establish one archive-wide origin using complete clips and annotated duration.
        origin_evidence = Counter()
        for stem in labels:
            lo, hi, count = ranges[stem]
            if lo in (0, 1) and hi - lo + 1 == count == round(labels[stem][1]*30):
                origin_evidence[lo] += 1
        if len(origin_evidence) != 1:
            raise ValueError(f"Cannot establish archive-wide frame index origin: {origin_evidence}")
        origin = next(iter(origin_evidence))
        wanted = defaultdict(dict)
        for stem, native, fields, extra, name in keypoint_directory(file):
            if stem in selected and (native-origin) % 3 == 0:
                n = native-origin
                if n in wanted[stem] or n < 0:
                    raise ValueError(f"Duplicate or negative frame {stem} {n}")
                wanted[stem][n] = (*member_position(fields, extra), name)
        output.mkdir(parents=True, exist_ok=True)
        manifest, quality = {}, {}
        for stem in sorted(wanted, key=lambda s: min(e[0] for e in wanted[s].values())):
            spans, duration = labels[stem]
            expected = round(duration*30)
            indices = np.arange(0, expected, 3)
            frames = np.zeros((len(indices), 104), dtype=np.float32)
            missing = 0
            for idx, n in enumerate(indices):
                entry = wanted[stem].get(n)
                if entry is None:
                    missing += 1
                else:
                    frames[idx] = normalize_openpose(read_frame(file, entry))
            if missing / len(indices) > .1 or frames[:,96].mean() < .5:
                rejected[stem] = f"missing sampled frames={missing}/{len(indices)}, valid shoulders={frames[:,96].mean():.3f}"
                continue
            times = (indices / 30).astype(np.float32)
            atomic_save(output / (stem+".npz"), lambda f: np.savez_compressed(f, times=times, features=frames))
            manifest[stem] = spans
            quality[stem] = {"raw_frame_bounds_count": ranges[stem], "duration": duration,
                             "missing_sampled": missing, "valid_fraction": frames[:,96:].mean(0).round(4).tolist()}
    # A classifier may use entire recordings or segmented tokens; don't substitute
    # same-noun utterances when no exact target is present.
    target_counts = {word: sum([s["gloss"] for s in spans] == [word, "곳", "무엇"]
                               for spans in manifest.values()) for word in sorted(NOUNS)}
    if not all(target_counts.values()):
        raise ValueError(f"Insufficient exact target questions after quality checks: {target_counts}")
    write_json(output / "preparation_audit.json", {
        "source_keys": [39583,39584], "source_bytes": SIZES, "keypoint_archive": str(keypoints),
        "morpheme_archive": str(morphemes), "frame_origin": origin, "origin_evidence": dict(origin_evidence),
        "expected_source_fps": 30, "output_fps": 10, "matched_labels": len(labels),
        "target_counts": target_counts, "selected_count": len(selected), "quality": quality, "rejected": rejected,
    })
    write_json(output / "manifest.json", manifest)
    print(f"Prepared {len(manifest)} Training clips, exact questions {target_counts}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keypoints", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.keypoints, args.labels, args.output)
