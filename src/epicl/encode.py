"""Tables as the network reads them: numerical columns as they are, every other column (strings, categories, booleans,
objects) as ordinal codes learned on the training rows, the way the training prior presented categorical columns
(standardised codes). A category unseen at fit gets the next code, with a warning. A missing cell stays missing (NaN),
in a numerical column as in a categorical one."""
from __future__ import annotations

import warnings

import numpy as np


class TableEncoder:
    """fit(X) learns which columns are categorical and their categories; transform(X) returns a float64 array."""

    def fit(self, X) -> "TableEncoder":
        import pandas as pd
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, dtype=object) if _not_numeric(X) else X)
        self.columns_ = list(df.columns) if isinstance(X, pd.DataFrame) else None
        self.categories_ = {}
        for i, (_, col) in enumerate(df.items()):
            if not _numeric(col):
                self.categories_[i] = sorted(pd.unique(col.dropna().astype("object")), key=lambda v: (str(type(v)), str(v)))
        self.n_features_ = df.shape[1]
        return self

    def transform(self, X) -> np.ndarray:
        import pandas as pd
        if isinstance(X, pd.DataFrame) and self.columns_ is not None:
            assert list(X.columns) == self.columns_, f"columns {list(X.columns)} differ from the fitted {self.columns_}"
        if not self.categories_ and not isinstance(X, pd.DataFrame) and not _not_numeric(X):
            return np.asarray(X, dtype=np.float64)
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X, dtype=object))
        assert df.shape[1] == self.n_features_, f"X has {df.shape[1]} features, fitted on {self.n_features_}"
        out = np.empty(df.shape, dtype=np.float64)
        for i, (_, col) in enumerate(df.items()):
            if i not in self.categories_:
                out[:, i] = pd.to_numeric(col, errors="raise").to_numpy(dtype=np.float64)
                continue
            cats = self.categories_[i]
            codes = {v: k for k, v in enumerate(cats)}
            vals = col.astype("object").where(col.notna(), None)
            unseen = sorted({str(v) for v in vals if v is not None and v not in codes})
            if unseen:
                warnings.warn(f"column {self.columns_[i] if self.columns_ else i}: categories unseen at fit {unseen[:5]}, "
                              f"coded {len(cats)}", stacklevel=3)
            out[:, i] = [np.nan if v is None else codes.get(v, len(cats)) for v in vals]
        return out


def _numeric(col) -> bool:
    import pandas as pd
    return (pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)) or _all_numbers(col)


def _all_numbers(col) -> bool:
    """An object column whose values are all numbers (or missing) is numerical."""
    import pandas as pd
    if not pd.api.types.is_object_dtype(col):
        return False
    return all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in col.dropna())


def _not_numeric(X) -> bool:
    return np.asarray(X).dtype.kind not in "biuf"
