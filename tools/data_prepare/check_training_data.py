# Copyright 2026 SenseTime Group Inc. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Check local training inputs without loading a model or starting workers."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from data.dataset_info import DATASET_INFO  # noqa: E402
from utils.parsing_output import iter_detection_regions, valid_region_shape  # noqa: E402

EDIT = {"general_edit", "cv_depth", "cv_normal"}
RECON = "recon3d_jsonl_sft"
COLOR = re.compile(r"<color>\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)</color>")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def entries(config):
    """Follow the dataset order and sampling defaults in PackedDataset."""
    require(isinstance(config, dict) and config, "expected a nonempty group mapping")
    total = 0
    for group, options in config.items():
        require(group in DATASET_INFO, f"unknown task group {group}")
        require(isinstance(options, dict), f"{group}: expected a mapping")
        required = ["image_transform_args"]
        if group.startswith("seg_") or group in EDIT or group == RECON:
            required.append("vit_image_transform_args")
        if group == RECON:
            required.extend(
                ["pointmap_vae_transform_args", "pointmap_vit_transform_args"]
            )
        elif group.startswith("cv_detection_") or group in {
            "vlm_sft",
            "camera_pose_sft",
        }:
            required.append("frame_sampler_args")
        for key in required:
            require(
                isinstance(options.get(key), dict), f"{group}: missing or invalid {key}"
            )
        weight = options.get("weight", 0)
        require(
            type(weight) in (int, float) and math.isfinite(weight) and weight >= 0,
            f"{group}: invalid weight",
        )
        total += weight
        registry = DATASET_INFO[group]
        names = options.get("dataset_names", list(registry))
        require(
            isinstance(names, list) and names,
            f"{group}: empty or invalid dataset_names",
        )
        limits = options.get("num_used_data", [None] * len(names))
        require(
            isinstance(limits, list) and len(limits) == len(names),
            f"{group}: num_used_data must match dataset_names in length",
        )
        for name, limit in zip(names, limits):
            require(
                isinstance(name, str) and name in registry,
                f"{group}: unknown dataset {name}",
            )
            meta = registry[name]
            if "num_used_data" not in options:
                limit = meta.get("num_total_samples")
            require(
                type(limit) is int and limit > 0,
                f"{group}/{name}: invalid sample limit",
            )
            yield group, name, weight, limit, meta
    require(total > 0, "at least one group needs a positive weight")


def resolve(roots, role, value):
    require(isinstance(value, str) and value.strip(), f"invalid {role} media path")
    path = Path(value)
    if path.is_absolute():
        return path
    root = roots.get(role) if isinstance(roots, dict) else roots
    require(root, f"relative media path needs {role}")
    return Path(root) / path


def decode(path, warnings):
    with Image.open(path) as image:
        image.load()
        if image.getexif().get(274, 1) != 1:
            warnings["EXIF orientation"] += 1
        return image.copy()


def check_regions(answer, warnings):
    seen = set()
    for label, kind, values in iter_detection_regions(answer, strict=True):
        require(label.strip(), "empty region label")
        require(valid_region_shape(kind, values), f"invalid {kind} coordinates")
        require(all(0 <= n <= 1 for n in values), f"{kind} outside normalized range")
        if kind == "bbox":
            x1, y1, x2, y2 = values
            require(x1 < x2 and y1 < y2, "degenerate bbox")
        key = (label, kind, tuple(values))
        if key in seen:
            warnings[f"duplicate {kind}"] += 1
        seen.add(key)
    if not seen and re.search(r"<(?:bbox|point|polygon)>", answer, re.I):
        raise ValueError("unparsed region tags")


def check_scene(row, roots, warnings):
    images, depths, cameras = row["image"], row["depth"], row["trajectory"]
    require(
        all(isinstance(x, list) for x in (images, depths, cameras))
        and len(images) == len(depths) == len(cameras) >= 2,
        "expected parallel image, depth and trajectory lists",
    )
    for rgb, depth, camera in zip(images, depths, cameras):
        decode(resolve(roots, "image_dir", rgb), warnings)
        path = resolve(roots, "depth_dir", depth)
        if not path.exists() and path.suffix == ".npy":
            path = path.with_suffix("")
            if path.suffix != ".png":
                path = Path(str(path) + ".png")
        if path.suffix == ".npy":
            array = np.load(path, allow_pickle=False)
        else:
            require(path.suffix == ".png", "expected PNG or NPY depth")
            array = np.asarray(decode(path, warnings))
            require(array.dtype == np.uint16, "expected 16-bit PNG depth")
        require(
            array.ndim == 2 or (array.ndim == 3 and array.shape[2] == 1),
            "expected single-channel depth",
        )
        require(np.isfinite(array).all() and (array > 0).any(), "invalid depth values")
        values = resolve(roots, "camera_dir", camera).read_text().split()
        params = [float(v) for v in values[:11]]
        require(
            len(params) == 11
            and all(map(math.isfinite, params))
            and params[0] > 0
            and params[1] > 0
            and any(params[4:8]),
            "invalid intrinsics or pose",
        )


def check_row(group, row, roots, warnings):
    require(isinstance(row, dict), "expected a JSON object")
    if group == RECON:
        return check_scene(row, roots, warnings)

    def load(value, role="input_dir"):
        return decode(resolve(roots, role, value), warnings)

    image = row.get("image")
    turns = row.get("conversations", [])
    if group in EDIT:
        require(
            isinstance(image, list) and len(image) == 2,
            "expected input and output images",
        )
        if "instruction" in row:
            require(
                isinstance(row["instruction"], str) and row["instruction"].strip(),
                "missing edit instruction",
            )
        else:
            require(
                len(turns) == 2
                and turns[0]["from"] == "human"
                and turns[0]["value"].strip(),
                "missing edit instruction",
            )
        source = load(image[0])
        target = load(image[1], "output_dir")
        if group != "general_edit":
            if source.size != target.size:
                warnings["geometry size differs from input"] += 1
            if group == "cv_normal":
                require(len(target.getbands()) >= 3, "expected multi-channel normals")
            if target.convert("L").getextrema() == (0, 0):
                warnings["black geometry target"] += 1
        return
    if group == "t2i_general":
        load(image, "output_dir")
        if not turns or turns[0]["from"] != "human" or not turns[0]["value"].strip():
            warnings["empty caption"] += 1
        return

    require("video" not in row, "video input is unsupported")
    require(isinstance(turns, list) and turns, "missing conversations")
    questions, answers = [], []
    for turn in turns:
        require(
            turn["from"] in ("human", "gpt") and turn["value"].strip(),
            "invalid conversation role or empty text",
        )
        (questions if turn["from"] == "human" else answers).append(turn["value"])
    require(questions and answers, "expected human and gpt turns")
    images = image if isinstance(image, list) else ([] if image is None else [image])
    require(images or group == "vlm_sft", "missing input image")
    if not group.startswith("seg_"):
        require(
            sum(q.count("<image>") for q in questions) == len(images),
            "image count differs from <image> placeholders",
        )
    sizes = [load(item).size for item in images]
    if group.startswith("seg_"):
        targets = row["seg"]
        targets = targets if isinstance(targets, list) else [targets]
        # The segmentation loader consumes a complete media list per turn.
        require(any("<image>" in q for q in questions), "missing <image> placeholder")
        for question in questions:
            if "<image>" in question:
                require(
                    question.count("<image>") == len(images),
                    "image count differs within turn",
                )
        require(targets and any("<SEG>" in a for a in answers), "missing <SEG> target")
        for answer in answers:
            if "<SEG>" in answer:
                require(
                    answer.count("<SEG>") == len(targets),
                    "mask count differs from <SEG> placeholders",
                )
        for item in targets:
            mask = load(item, "output_dir")
            if len(sizes) == 1 and mask.size != sizes[0]:
                warnings["mask size differs from input"] += 1
            if len(targets) == 1 and group == "seg_instance_sft":
                palette = mask.convert("RGB").getcolors(maxcolors=4096)
                colors = [tuple(map(int, c)) for a in answers for c in COLOR.findall(a)]
                require(
                    len(colors) == sum(a.count("<color>") for a in answers)
                    and all(max(c) <= 255 for c in colors),
                    "invalid RGB label",
                )
                if not colors:
                    warnings["empty color legend"] += 1
                elif len(set(colors)) != len(colors):
                    warnings["repeated color in legend"] += 1
                if palette is None:
                    warnings["mask has over 4096 colors"] += 1
                elif set(colors) - {c for _, c in palette}:
                    warnings["label color missing from mask"] += 1
    elif group.startswith(
        ("cv_detection_bbox", "cv_detection_point", "cv_detection_ocr")
    ):
        for answer in answers:
            check_regions(answer, warnings)


def inspect_dataset(entry, sample):
    group, name, weight, limit, meta = entry
    errors, warnings = [], Counter()
    path = meta.get("jsonl_path")
    result = dict(
        group=group,
        name=name,
        weight=weight,
        limit=limit,
        jsonl_path=path,
        rows_checked=0,
        invalid_rows=0,
        errors=errors,
        warnings=warnings,
    )
    seen = set()
    digest = hashlib.sha256()
    try:
        require(
            isinstance(path, str) and path.strip(),
            "set jsonl_path or remove this entry from the selected config",
        )
        with open(path, "rb") as stream:
            for line, raw in enumerate(islice(stream, sample), start=1):
                result["rows_checked"] = line
                if sample is None:
                    digest.update(raw)
                key = hashlib.sha256(raw.strip()).digest()
                if key in seen:
                    warnings["duplicate row"] += 1
                seen.add(key)
                try:
                    check_row(group, json.loads(raw), meta["data_dir"], warnings)
                except (
                    KeyError,
                    TypeError,
                    ValueError,
                    AttributeError,
                    IndexError,
                    EOFError,
                    SyntaxError,
                    OSError,
                    OverflowError,
                    Image.DecompressionBombError,
                ) as exc:
                    result["invalid_rows"] += 1
                    if len(errors) < 10:
                        errors.append(f"line {line}: {exc}")
            if not result["rows_checked"]:
                errors.append("empty JSONL")
            if sample is None:
                result["sha256"] = digest.hexdigest()
                if result["rows_checked"] < limit:
                    warnings["fewer rows than sampling limit"] += 1
    except (ValueError, OSError) as exc:
        errors.append(str(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--sample-per-dataset",
        type=int,
        default=32,
        metavar="N",
        help="inspect the first N rows of each source (default 32)",
    )
    mode.add_argument(
        "--full", action="store_true", help="inspect all rows and hash each JSONL"
    )
    parser.add_argument(
        "--report-dir", type=Path, help="write report.json in this directory"
    )
    args = parser.parse_args()
    if args.sample_per_dataset < 1:
        parser.error("sample size must be positive")
    try:
        selected = list(
            entries(yaml.safe_load(args.config.read_text(encoding="utf-8")))
        )
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    sample = None if args.full else args.sample_per_dataset
    reports = []
    for entry in selected:
        report = inspect_dataset(entry, sample)
        reports.append(report)
        status = "FAIL" if report["errors"] else "OK"
        print(
            f"{status} {report['group']}/{report['name']} rows={report['rows_checked']} "
            f"invalid={report['invalid_rows']} warnings={dict(report['warnings'])}"
        )
        for error in report["errors"]:
            print(f"  {error}")
    failed = sum(bool(r["errors"]) for r in reports)
    print(f"{len(reports)} datasets, {failed} failed")
    if args.report_dir:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        output = dict(
            config=str(args.config),
            sample_per_dataset=sample,
            failed=failed,
            datasets=reports,
        )
        (args.report_dir / "report.json").write_text(
            json.dumps(output, indent=2) + "\n", encoding="utf-8"
        )
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
