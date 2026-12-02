# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Backend implementations for relational data processing."""

from epicl._sdm.relational.backend._pyg_lib import PyGLibRelationalSampler
from epicl._sdm.relational.backend._cugraph import CuGraphRelationalSampler

__all__ = [
    "PyGLibRelationalSampler",
    "CuGraphRelationalSampler",
]
