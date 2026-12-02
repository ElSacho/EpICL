# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): import paths renamed to epicl._sdm. See epicl/_sdm/VENDORED.md.

"""Categorical preprocessing transforms."""

from epicl._sdm.processing.categorical.align import AlignCategories
from epicl._sdm.processing.categorical.shuffle import ShuffleCategories
from epicl._sdm.processing.categorical.impute import ImputeMode
from epicl._sdm.processing.categorical.count import AddCategoryCounts

__all__ = [
    "AlignCategories",
    "ShuffleCategories",
    "ImputeMode",
    "AddCategoryCounts",
]
