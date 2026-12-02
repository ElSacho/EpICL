# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): reduced to the parts kept in this copy, import paths renamed
# to epicl._sdm. See epicl/_sdm/VENDORED.md.

"""Kumo model components (this copy keeps Kumo-Tabular only)."""

from epicl._sdm.models.kumo.tabular import KumoTabular


__all__ = [
    "KumoTabular",
]
