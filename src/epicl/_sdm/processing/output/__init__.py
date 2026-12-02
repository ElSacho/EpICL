# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): import paths renamed to epicl._sdm. See epicl/_sdm/VENDORED.md.

"""Output postprocessing transforms."""

from epicl._sdm.processing.output.reduce import AverageEstimators
from epicl._sdm.processing.output.softmax import Softmax
from epicl._sdm.processing.output.sort import SortQuantiles

__all__ = [
    "AverageEstimators",
    "Softmax",
    "SortQuantiles",
]
