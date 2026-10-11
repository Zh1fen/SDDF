# Copyright (c) Tencent Inc. All rights reserved.
# Derived from YOLO-World; original copyright notices are retained.
# SDDF licensing/provenance notice updated on 2026-10-11.
# Applicable terms and sources: see LICENSE and third_party/THIRD_PARTY_NOTICES.md.

import importlib.metadata as importlib_metadata

try:
    __version__ = importlib_metadata.version(__package__ or __name__)
except importlib_metadata.PackageNotFoundError:
    __version__ = '0.0.0'


from .models import *  # noqa
from .datasets import *  # noqa
from .engine import *  # noqa
