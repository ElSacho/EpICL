"""EpICL: tabular in-context regression with a joint predictive law and an epistemic / aleatoric split."""

from .regressor import EpICLRegressor, EpiCopulaRegressor, KumoEpiRegressor

__version__ = "0.2.0"
__all__ = ["EpICLRegressor", "EpiCopulaRegressor", "KumoEpiRegressor"]
