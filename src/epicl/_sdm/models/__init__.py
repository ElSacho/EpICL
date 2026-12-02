# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): reduced to the parts kept in this copy, import paths renamed
# to epicl._sdm. See epicl/_sdm/VENDORED.md.

"""Structured Data Models (this copy keeps Kumo-Tabular only)."""

from epicl._sdm.models.base import ICLModel
from epicl._sdm.models.ecoc import ECOC
from epicl._sdm.models.kumo import KumoTabular


__all__ = [
    "ICLModel",
    "ECOC",
    "KumoTabular",
]
