# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): import paths renamed to epicl._sdm. See epicl/_sdm/VENDORED.md.

"""Neural network modules for structured data models."""

from epicl._sdm.nn.rope import RotaryEmbedding
from epicl._sdm.nn.glu import SwiGLU
from epicl._sdm.nn.softplus import SoftplusScale
from epicl._sdm.nn.rms_norm import RMSNorm
from epicl._sdm.nn.scaling import QueryScaling, QASSMax, LogScale, GatedLogScale
from epicl._sdm.nn.attention import SDPA, Attention, TransformerBlock
from epicl._sdm.nn.set_transformer import InducedTransformerBlock


__all__ = [
    "RotaryEmbedding",
    "SwiGLU",
    "SoftplusScale",
    "RMSNorm",
    "QueryScaling",
    "QASSMax",
    "LogScale",
    "GatedLogScale",
    "SDPA",
    "Attention",
    "TransformerBlock",
    "InducedTransformerBlock",
]
