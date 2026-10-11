#!/usr/bin/env python3
# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

"""Convert OVCOD-D YOLO labels and descriptions to COCO/LVIS JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image


def load_descriptions(info_dir: Path) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for split in ("train", "test"):
        path = info_dir / f"COD-D-with_redant_{split}_image_descriptions_processed.json"
        if not path.exists():
            path = info_dir / f"COD-D-with_redant_{split}_image_descriptions.json"
        if path.exists():
            merged.update(json.loads(path.read_text(encoding="utf-8")))
    return merged


def category_records(mapping: dict[str, int]) -> list[dict[str, Any]]:
    return [
        {"id": category_id, "name": name, "supercategory": "object", "frequency": "f"}
        for name, category_id in sorted(mapping.items(), key=lambda item: item[1])
    ]


def make_split(
    split: str,
    dataset_dir: Path,
    mapping: dict[str, int],
    descriptions: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, int]]:
    image_dir = dataset_dir / "images" / split
    label_dir = dataset_dir / "labels" / split
    image_paths = sorted(image_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No JPG images found in {image_dir}; extract data/OVCOD-D/images first")

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    image_texts: list[dict[str, Any]] = []
    annotation_texts: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    missing_description = 0
    annotation_id = 1

    for image_id, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as image:
            width, height = image.size
        file_name = image_path.name
        images.append({
            "id": image_id,
            "file_name": file_name,
            "height": height,
            "width": width,
            "neg_category_ids": [],
            "not_exhaustive_category_ids": [],
            "coco_url": file_name,
        })

        description = descriptions.get(file_name)
        if description is None:
            missing_description += 1
        else:
            image_texts.append({
                "image_id": image_id,
                "file_name": file_name,
                "background": description.get("background_description", ""),
                "captions": [description.get("species_name", "")],
                "meta": {"raw": description},
            })

        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label file for {file_name}: {label_path}")
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            values = line.split()
            if len(values) != 5:
                raise ValueError(f"Expected 5 YOLO values in {label_path}:{line_number}, got {line!r}")
            category_id, cx, cy, box_width, box_height = map(float, values)
            category_id = int(category_id)
            if category_id not in {int(value) for value in mapping.values()}:
                raise ValueError(f"Unknown category id {category_id} in {label_path}:{line_number}")
            width_px = box_width * width
            height_px = box_height * height
            x = (cx * width) - width_px / 2
            y = (cy * height) - height_px / 2
            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [x, y, width_px, height_px],
                "area": width_px * height_px,
                "iscrowd": 0,
                "segmentation": [],
            })

            if description is not None:
                annotation_texts.append({
                    "annotation_id": annotation_id,
                    "image_id": image_id,
                    "object_phrases": description.get("annotation_texts", []),
                    "description": " ".join(description.get("annotation_texts", [])),
                    "meta": {"raw": description},
                })
                relations.append({
                    "image_id": image_id,
                    "annotation_id": annotation_id,
                    "text": description.get("relations", ""),
                    "rel_type": "visual_relationship",
                })
            annotation_id += 1

    result = {
        "info": {"description": "OVCOD-D converted from YOLO labels"},
        "images": images,
        "annotations": annotations,
        "categories": category_records(mapping),
        "image_texts": image_texts,
        "annotation_texts": annotation_texts,
        "relations": relations,
    }
    return result, {"images": len(images), "annotations": len(annotations), "missing_description": missing_description}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/OVCOD-D"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/OVCOD-D/annotations"))
    args = parser.parse_args()

    mapping = json.loads((args.dataset_dir / "class_mapping").read_text(encoding="utf-8"))
    descriptions = load_descriptions(Path("data/OVCOD_RAN/Info"))
    source_texts_path = args.dataset_dir / "texts" / "generated_class_texts.json"
    source_texts = json.loads(source_texts_path.read_text(encoding="utf-8"))
    id_texts = {str(category_id): source_texts[name] for name, category_id in mapping.items()}
    id_texts_path = args.dataset_dir / "texts" / "generated_class_texts_id.json"
    id_texts_path.write_text(
        json.dumps(id_texts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"class texts: {len(id_texts)} classes -> {id_texts_path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        result, stats = make_split(split, args.dataset_dir, mapping, descriptions)
        output_path = args.output_dir / f"{split}.json"
        output_path.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"{split}: {stats['images']} images, {stats['annotations']} annotations, "
              f"{stats['missing_description']} images without descriptions -> {output_path}")


if __name__ == "__main__":
    main()
