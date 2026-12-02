# Third-party notices

## Code

- **NVIDIA structured-data-models** (`src/epicl/_sdm/`): a modified copy, Apache License 2.0, Copyright (c) 2026
  NVIDIA CORPORATION & AFFILIATES. Licence: `src/epicl/_sdm/LICENSE`. The modifications and the third-party code
  inside it (TabICLv2, TabFM, TabPFN Extensions) are listed in `src/epicl/_sdm/VENDORED.md`.
- **TabICLv2** (https://github.com/soda-inria/tabicl), BSD 3-Clause, Copyright (c) 2025, Soda team @ Inria.
  `src/epicl/gp.py` and `src/epicl/law.py` follow the deep-GP head code of the TabICL fork the model was developed in,
  and `QuantileLaw` in `src/epicl/copula.py` follows its `QuantileDistribution` (exponential tails).
  Licence: `src/epicl/_sdm/models/tabiclv2/LICENSE`.

## Weights

The weights are not part of this package. On first use they are downloaded from the Hugging Face Hub. They contain
NVIDIA's Kumo-Tabular S and L weights (https://huggingface.co/nvidia/Kumo-Tabular, revision v1.0.0), released under
the OpenMDW License 1.1, and are distributed under the same licence. See the model card of the weight repository.
