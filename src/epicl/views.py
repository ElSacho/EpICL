"""The estimator ensemble, the way Kumo-Tabular ensembles its estimators (nature/benchmark/ml_members.py): estimator i
sees the table through member i of Kumo-Tabular's default recipe, fitted on the training rows (per-member numerical
transform, round robin Identity / PowerTransform / RobustScale + ClipSoft / RankGaussian, ClipSigma 4, FlipSign and
ShuffleColumns of the columns, SelectColumns(500)), drawn on the CPU from a seeded generator (0 in the paper), and the
target through the recipe's FlipSign s_i = +-1. One estimator: the raw table, no recipe.

kumo (the amortised copula, whose trunk reads exactly what Kumo-Tabular's reads): every estimator is a recipe member,
a single one too, and each keeps what the recipe makes of the target, yc[i] = s_i (y - m) / sd, and its mask of
categorical columns cat[i]."""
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
    gives the views of new rows. kumo: also each member's target yc[i], categorical mask cat[i], and m, sd."""

    def __init__(self, X: np.ndarray, y: np.ndarray, n: int, seed: int = 0, kumo: bool = False) -> None:
        self.n = n
        if n == 1 and not kumo:
            self.rec, self.xc, self.sign = None, [X.astype(np.float32)], [1.0]
            return
        from ._sdm.models import KumoTabular
        from ._sdm.processing.execution import RecipeExecution
        yf = y.astype(np.float32)
        self.rec = RecipeExecution(KumoTabular.default_recipe())
        ctx = _table(X, yf)
        cs = self.rec.fit_transform(x=ctx.drop_columns("y"), y=ctx[:, "y"], related_tables=None, num_members=n,
                                    generator=torch.Generator().manual_seed(seed))
        self.xc = [c.x.numerical.float().numpy() for c in cs]        # float32, as the network reads them
        self.sign = [float(np.sign(c.y.numerical[:, 0].double().numpy() @ yf)) for c in cs]
        if kumo:
            from ._sdm import Stype
            self.yc = [c.y.numerical[:, 0].numpy() for c in cs]
            self.cat = [np.array([c.input_stypes.get(k) == Stype.categorical for k in c.x.columns[Stype.numerical]]) for c in cs]
            y0, yd = yf.astype(np.float64), self.yc[0].astype(np.float64) * self.sign[0]   # yd = (y - m) / sd
            self.sd = float(((y0 - y0.mean()) * (yd - yd.mean())).sum() / ((yd - yd.mean()) ** 2).sum())
            self.m = float(y0.mean() - self.sd * yd.mean())

    def transform(self, Xq: np.ndarray) -> list[np.ndarray]:
        if self.rec is None:
            return [Xq.astype(np.float32)]
        return [q.x.numerical.float().numpy() for q in self.rec.transform(x=_table(Xq), related_tables=None)]
