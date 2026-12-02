# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): reduced to the parts kept in this copy, import paths renamed
# to epicl._sdm. See epicl/_sdm/VENDORED.md.

"""Structured data modeling primitives."""

from epicl._sdm._constants import NaT
from epicl._sdm.stype import Stype, StypeLike, infer_stypes
from epicl._sdm.task import Task, TaskLike
from epicl._sdm.tensor import (
    VarLenTensor,
    StringTensor,
    NullableTensor,
    CategoricalTensor,
    ColumnarTensor,
    TableTensor,
)
from epicl._sdm.ensemble import EnsembleData, EnsembleTable
from epicl._sdm.relational import (
    Relationship,
    RelationalData,
    TaskLink,
    RelatedTables,
)
from epicl._sdm.processing import Recipe
from epicl._sdm import models

__version__ = "0+vendored"  # a frozen copy, see epicl/_sdm/VENDORED.md

__all__ = [
    "NaT",
    "Stype",
    "StypeLike",
    "Task",
    "TaskLike",
    "infer_stypes",
    "VarLenTensor",
    "StringTensor",
    "NullableTensor",
    "CategoricalTensor",
    "ColumnarTensor",
    "TableTensor",
    "EnsembleData",
    "EnsembleTable",
    "Relationship",
    "RelationalData",
    "TaskLink",
    "RelatedTables",
    "Recipe",
    "models",
    "__version__",
]
