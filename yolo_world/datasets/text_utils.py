# Copyright (c) 2026 Yifeng Zhan and the SDDF contributors.
# SPDX-License-Identifier: GPL-3.0-only
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

"""Validate class descriptions and align them to explicit dataset labels."""

import json
from typing import Any, List, Optional, Sequence


def _unique_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate class-text JSON key: {key!r}')
        result[key] = value
    return result


def load_class_texts(path: str) -> Any:
    """Load a required description file without hiding missing/invalid input."""
    with open(path, 'r', encoding='utf-8') as handle:
        try:
            return json.load(handle, object_pairs_hook=_unique_object)
        except ValueError as error:
            raise ValueError(f'Invalid class-text file {path!r}: {error}') from error


def align_class_texts(
        raw: Any,
        category_ids: Optional[Sequence[int]] = None,
        class_names: Optional[Sequence[str]] = None) -> List[List[str]]:
    """Return descriptions in model-label order, never JSON insertion order.

    Numeric dictionary keys denote annotation category IDs. Without a dataset
    mapping, only a contiguous zero-based vocabulary is unambiguous. Named keys
    require an explicit class-name order. Lists are already in model-label order.
    """
    if category_ids is not None:
        category_ids = list(category_ids)
        if len(set(category_ids)) != len(category_ids):
            raise ValueError('Dataset category IDs must be unique')
    if class_names is not None:
        class_names = list(class_names)
        if len(set(class_names)) != len(class_names):
            raise ValueError('Dataset class names must be unique')
        if category_ids is not None and len(class_names) != len(category_ids):
            raise ValueError('Category IDs and class names must have equal lengths')

    if isinstance(raw, list):
        ordered = raw
        expected = category_ids if category_ids is not None else class_names
        if expected is not None and len(raw) != len(expected):
            raise ValueError('Class-text list length does not match the dataset vocabulary')
    elif isinstance(raw, dict):
        numeric = {}
        for key, value in raw.items():
            try:
                category_id = int(key)
            except (TypeError, ValueError):
                numeric = None
                break
            if category_id < 0 or str(category_id) != str(key):
                raise ValueError(f'Invalid category-ID key: {key!r}')
            if category_id in numeric:
                raise ValueError(f'Duplicate category ID: {category_id}')
            numeric[category_id] = value
        if numeric is not None:
            if category_ids is None:
                category_ids = sorted(numeric)
                if category_ids != list(range(len(numeric))):
                    raise ValueError('Non-contiguous category IDs require a dataset mapping')
            if set(numeric) != set(category_ids):
                raise ValueError('Class-text category IDs do not match the dataset vocabulary')
            ordered = [numeric[category_id] for category_id in category_ids]
        else:
            if class_names is None or set(raw) != set(class_names):
                raise ValueError('Named class texts require the matching dataset class order')
            ordered = [raw[name] for name in class_names]
    else:
        raise TypeError('Class texts must be a list or a dictionary')

    if not ordered:
        raise ValueError('The class-text vocabulary must not be empty')
    descriptions = []
    for label, captions in enumerate(ordered):
        if isinstance(captions, str):
            captions = [captions]
        if not isinstance(captions, list) or not captions:
            raise ValueError(f'Model label {label} has no sub-descriptions')
        if any(not isinstance(caption, str) or not caption.strip() for caption in captions):
            raise ValueError(f'Model label {label} has an invalid sub-description')
        descriptions.append(list(captions))
    return descriptions
