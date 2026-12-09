"""Import all model modules so that their @register decorators run.

New model module? Add one import line here.
"""
from . import fiscal, ml, multivariate, structural, univariate, yield_curve  # noqa: F401
from .base import BAND_LEVELS, REGISTRY, ForecastResult, Model, Param, get_model  # noqa: F401
