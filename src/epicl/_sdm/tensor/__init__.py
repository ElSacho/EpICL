# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): import paths renamed to epicl._sdm. See epicl/_sdm/VENDORED.md.

"""Structured data containers."""

from epicl._sdm.tensor.var_len import VarLenTensor
from epicl._sdm.tensor.string import StringTensor
from epicl._sdm.tensor.nullable import NullableTensor
from epicl._sdm.tensor.categorical import CategoricalTensor
from epicl._sdm.tensor.columnar import ColumnarTensor
from epicl._sdm.tensor.table import TableTensor

__all__ = [
    "VarLenTensor",
    "StringTensor",
    "NullableTensor",
    "CategoricalTensor",
    "ColumnarTensor",
    "TableTensor",
]
