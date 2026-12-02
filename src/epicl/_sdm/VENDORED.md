# Vendored copy of NVIDIA structured-data-models (`sdm`)

This folder is a frozen copy of the `sdm` package from
[NVIDIA/structured-data-models](https://github.com/NVIDIA/structured-data-models): the version the EpICL models were
trained and evaluated with. It builds Kumo-Tabular's network, whose frozen trunk EpICL runs, and runs Kumo-Tabular's
own preprocessing recipe and estimator ensemble (EpICL's views, and the marginals of `KumoEpiRegressor`). Keeping a copy means later
changes upstream (the code was reorganised since) cannot change or break this package. It is licensed under the
Apache License 2.0 (`LICENSE`, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES).

Modifications made to the original files (Apache License 2.0, section 4(b)):

- Every `import sdm...` / `from sdm...` was rewritten to `epicl._sdm...`, so this copy never clashes with an installed
  `sdm`.
- Removed the parts that Kumo-Tabular regression does not use: `models/tabiclv2` (code; its `LICENSE` is kept for
  `nn/scaling.py`), `models/tabfm` (except `cell_embedding.py` and its `LICENSE`), `models/timesfm3`,
  `models/kumo/relational`, `models/kumo/timeseries`, `explain`, `evaluation`.
- `__init__.py`, `models/__init__.py`, `models/kumo/__init__.py`, `models/tabfm/__init__.py`: reduced to the kept
  parts. `__version__` is fixed to `"0+vendored"`.
- `nn/scaling.py`: the path of the TabICLv2 licence in its header.
- The pretrained-weight download (`KumoTabular(pretrained=True)`) is never called: `epicl` loads Kumo-Tabular's
  weights from its own release.

Each of the 93 modified files says so under its header, in a line starting with `Modified by the EpICL authors`. The
19 other Python files are unchanged copies.

Third-party code inside this copy, with its licence:

- `nn/scaling.py`: derived from TabICLv2, BSD 3-Clause, `models/tabiclv2/LICENSE`.
- `nn/glu.py`, `nn/softplus.py`, `models/tabfm/cell_embedding.py`: derived from TabFM, Apache License 2.0,
  `models/tabfm/LICENSE`.
- `models/ecoc.py`: derived from TabPFN Extensions, Apache License 2.0, `third_party/tabpfn-extensions/LICENSE`.
