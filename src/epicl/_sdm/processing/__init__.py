# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): import paths renamed to epicl._sdm. See epicl/_sdm/VENDORED.md.

"""Processors for structured data tables."""

from epicl._sdm.processing.base import Processor, InvertibleMixin
from epicl._sdm.processing.ensemble import (
    EnsembleProcessor,
    EnsembleInvertibleMixin,
)
from epicl._sdm.processing.common import (
    Identity,
    Callable,
    Sequential,
    DropStypes,
    StypeDispatch,
    TaskDispatch,
    TableDispatch,
    EnsembleProcessorAdapter,
    Choice,
    ToNumerical,
    ShuffleColumns,
    SelectColumns,
)
from epicl._sdm.processing.text import TFIDF, SentenceTransformer
from epicl._sdm.processing.numerical import (
    Cast,
    Clip,
    ClipQuantiles,
    ClipSigma,
    ClipSoft,
    ImputeMean,
    PowerTransform,
    QuantileTransform,
    RankGaussian,
    Standardize,
    RobustScale,
    FlipSign,
    DropConstantColumns,
    PCA,
    RandomProjection,
)
from epicl._sdm.processing.categorical import (
    AlignCategories,
    ShuffleCategories,
    ImputeMode,
    AddCategoryCounts,
)
from epicl._sdm.processing.datetime import AddCalendarFields
from epicl._sdm.processing.output import AverageEstimators, Softmax, SortQuantiles
from epicl._sdm.processing.recipe import Recipe

__all__ = [
    "Processor",
    "InvertibleMixin",
    "EnsembleInvertibleMixin",
    "EnsembleProcessorAdapter",
    "Identity",
    "Callable",
    "Sequential",
    "DropStypes",
    "StypeDispatch",
    "TaskDispatch",
    "TableDispatch",
    "EnsembleProcessor",
    "Choice",
    "ToNumerical",
    "ShuffleColumns",
    "SelectColumns",
    "TFIDF",
    "SentenceTransformer",
    "Cast",
    "Clip",
    "ClipQuantiles",
    "ClipSigma",
    "ClipSoft",
    "ImputeMean",
    "PowerTransform",
    "QuantileTransform",
    "RankGaussian",
    "Standardize",
    "RobustScale",
    "FlipSign",
    "DropConstantColumns",
    "PCA",
    "RandomProjection",
    "AlignCategories",
    "ShuffleCategories",
    "ImputeMode",
    "AddCategoryCounts",
    "AddCalendarFields",
    "AverageEstimators",
    "Softmax",
    "SortQuantiles",
    "Recipe",
]
