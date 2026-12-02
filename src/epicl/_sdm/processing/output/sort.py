# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified by the EpICL authors (2026): import paths renamed to epicl._sdm. See epicl/_sdm/VENDORED.md.

from epicl._sdm import Stype, TableTensor
from epicl._sdm.processing import Processor


class SortQuantiles(Processor):
    r"""Sort quantile predictions in ascending order."""

    handles_stypes = frozenset({Stype.numerical})
    requires_fit = False

    def _transform(self, table: TableTensor) -> TableTensor:
        numerical = table.numerical.sort(dim=-1).values
        return table.replace_blocks(numerical=numerical)
