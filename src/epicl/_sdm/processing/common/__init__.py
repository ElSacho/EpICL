# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): import paths renamed to epicl._sdm. See epicl/_sdm/VENDORED.md.

"""Cross-stype processors."""

from epicl._sdm.processing.common.identity import Identity
from epicl._sdm.processing.common.callable import Callable
from epicl._sdm.processing.common.sequential import Sequential
from epicl._sdm.processing.common.drop import DropStypes
from epicl._sdm.processing.common.stype import StypeDispatch
from epicl._sdm.processing.common.task import TaskDispatch
from epicl._sdm.processing.common.table import TableDispatch
from epicl._sdm.processing.common.ensemble import EnsembleProcessorAdapter
from epicl._sdm.processing.common.choice import Choice
from epicl._sdm.processing.common.to_numerical import ToNumerical
from epicl._sdm.processing.common.shuffle import ShuffleColumns
from epicl._sdm.processing.common.select import SelectColumns

__all__ = [
    "Identity",
    "Callable",
    "Sequential",
    "DropStypes",
    "StypeDispatch",
    "TaskDispatch",
    "TableDispatch",
    "EnsembleProcessorAdapter",
    "Choice",
    "ToNumerical",
    "ShuffleColumns",
    "SelectColumns",
]
