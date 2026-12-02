"""The estimator ensemble, the way Kumo-Tabular ensembles its estimators (nature/benchmark/ml_members.py): estimator i
sees the table through member i of Kumo-Tabular's default recipe, fitted on the training rows (per-member numerical
transform, round robin Identity / PowerTransform / RobustScale + ClipSoft / RankGaussian, ClipSigma 4, FlipSign and
ShuffleColumns of the columns, SelectColumns(500)), drawn on the CPU from a seeded generator (0 in the paper), and the
target through the recipe's FlipSign s_i = +-1. One estimator: the raw table, no recipe."""
from __future__ import annotations

import numpy as np
import torch


def _table(X: np.ndarray, y: np.ndarray | None = None):
    import pandas as pd
    from ._sdm import TableTensor, infer_stypes
    df = pd.DataFrame(X.astype(np.float32), columns=[f"x{i}" for i in range(X.shape[1])])
    if y is not None:
        df["y"] = y.astype(np.float32)
    return TableTensor.from_pandas(df=df, stypes=infer_stypes(df, overrides={c: "numerical" for c in df.columns}), device="cpu")


class Views:
    """The n views of a training set (X, y): their training features xc[i] and target signs sign[i]; transform(Xq)
    gives the views of new rows."""

    def __init__(self, X: np.ndarray, y: np.ndarray, n: int, seed: int = 0) -> None:
        self.n = n
        if n == 1:
            self.rec, self.xc, self.sign = None, [X], [1.0]
            return
        from ._sdm.models import KumoTabular
        from ._sdm.processing.execution import RecipeExecution
        yf = y.astype(np.float32)
        self.rec = RecipeExecution(KumoTabular.default_recipe())
        ctx = _table(X, yf)
        cs = self.rec.fit_transform(x=ctx.drop_columns("y"), y=ctx[:, "y"], related_tables=None, num_members=n,
                                    generator=torch.Generator().manual_seed(seed))
        self.xc = [c.x.numerical.double().numpy() for c in cs]
        self.sign = [float(np.sign(c.y.numerical[:, 0].double().numpy() @ yf)) for c in cs]

    def transform(self, Xq: np.ndarray) -> list[np.ndarray]:
        if self.rec is None:
            return [Xq]
        return [q.x.numerical.double().numpy() for q in self.rec.transform(x=_table(Xq), related_tables=None)]
