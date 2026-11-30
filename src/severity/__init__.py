"""
Severity Modeling and Assessment Package.
Includes classical ML, deep vision models, and multimodal fusion architectures.
"""

from src.severity.index_calculator import TransparentSeverityIndexCalculator, DEFAULT_DEFECT_WEIGHTS
from src.severity.ml_models import SeverityMLModelTrainer
from src.severity.neural_severity import EfficientNetV2SeverityModel
from src.severity.ordinal_evaluator import OrdinalSeverityEvaluator
from src.severity.uncertainty import (
    MonteCarloUncertaintyEstimator,
    ConformalPredictionCalibrator,
    TemperatureScaler,
    evaluate_qc_triage,
    get_triage_category,
    load_frozen_qc_config
)
from src.severity.multimodal_fusion import (
    MultimodalSeverityFusionModel,
    FeatureStandardScaler,
    FEATURE_COLS_38,
    prepare_38d_feature_dataframe
)

__all__ = [
    "TransparentSeverityIndexCalculator",
    "DEFAULT_DEFECT_WEIGHTS",
    "SeverityMLModelTrainer",
    "EfficientNetV2SeverityModel",
    "OrdinalSeverityEvaluator",
    "MonteCarloUncertaintyEstimator",
    "ConformalPredictionCalibrator",
    "TemperatureScaler",
    "evaluate_qc_triage",
    "get_triage_category",
    "load_frozen_qc_config",
    "MultimodalSeverityFusionModel",
    "FeatureStandardScaler",
    "FEATURE_COLS_38",
    "prepare_38d_feature_dataframe"
]
