import json
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
from scipy.optimize import minimize

# Path to centralized validation-derived QC configuration
FROZEN_QC_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "configs/qc_triage_config.json"

# Validation-derived 95th and 75th percentile frozen thresholds (strictly zero test leakage)
DEFAULT_MAX_MC_STD = 2.045
DEFAULT_MAX_CONFORMAL_WIDTH = 17.561
DEFAULT_MODERATE_MC_STD = 1.644
DEFAULT_MODERATE_CONFORMAL_WIDTH = 14.115
DEFAULT_CRITICAL_SEVERITY_THRESHOLD = 62.0


def load_frozen_qc_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """
    Loads frozen QC triage thresholds calibrated strictly on validation data.
    Falls back to frozen validation constants if config file is absent.
    Top-level dictionary mirrors 'thresholds' keys for direct lookup.
    """
    p = Path(config_path) if config_path else FROZEN_QC_CONFIG_PATH
    data: Dict[str, Any] = {}
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {
            "policy_name": "validation_frozen_multimodal_qc_triage",
            "thresholds": {
                "max_mc_std": DEFAULT_MAX_MC_STD,
                "max_conformal_width": DEFAULT_MAX_CONFORMAL_WIDTH,
                "moderate_mc_std": DEFAULT_MODERATE_MC_STD,
                "moderate_conformal_width": DEFAULT_MODERATE_CONFORMAL_WIDTH,
                "min_detector_confidence": 0.50,
                "moderate_detector_confidence": 0.70,
                "critical_severity_threshold": DEFAULT_CRITICAL_SEVERITY_THRESHOLD,
                "flag_critical": True
            }
        }
    # Mirror nested threshold keys at top level for seamless dictionary access
    th = data.get("thresholds", {})
    for k, v in th.items():
        if k not in data:
            data[k] = v
    return data

def get_triage_category(reasons: List[str]) -> str:
    """
    Categorizes the triage signal to distinguish high physical severity from high epistemic uncertainty:
    - 'HIGH_SEVERITY': Triggered solely by critical defect severity.
    - 'HIGH_UNCERTAINTY': Triggered by model uncertainty (MC std, conformal width, detector conf).
    - 'BOTH': Triggered by both critical severity and high uncertainty.
    - 'NOMINAL': No human review required.
    """
    has_severity = any("Critical severity" in r for r in reasons)
    has_uncertainty = any(
        ("High epistemic" in r) or ("Wide conformal" in r) or ("Low detector" in r) or ("High predictive entropy" in r)
        for r in reasons
    )
    if has_severity and has_uncertainty:
        return "BOTH"
    elif has_severity:
        return "HIGH_SEVERITY"
    elif has_uncertainty:
        return "HIGH_UNCERTAINTY"
    return "NOMINAL"


def evaluate_qc_triage(
    detector_confidence: float,
    mc_dropout_std: float,
    conformal_interval_width: float,
    min_detector_confidence: float = 0.50,
    max_mc_std: float = 8.0,
    max_conformal_width: float = 30.0,
    moderate_detector_confidence: float = 0.70,
    moderate_mc_std: float = 5.0,
    moderate_conformal_width: float = 20.0,
    predicted_severity: Optional[float] = None,
    critical_severity_threshold: float = 62.0,
    flag_critical: bool = False
) -> Tuple[str, bool, List[str]]:
    """
    Evaluates multi-factor Quality Control (QC) triage status based on multiple uncertainty signals:
    1. Object detector confidence
    2. Epistemic uncertainty (MC Dropout predictive standard deviation)
    3. Conformal prediction interval width (upper - lower bound)
    4. Critical severity threshold override (optional, flags S >= 62.0 for human verification)

    Returns:
        qc_status: "HIGH_CONFIDENCE", "MODERATE_CONFIDENCE", or "HUMAN_REVIEW_REQUIRED"
        requires_human_triage: bool (True if HUMAN_REVIEW_REQUIRED)
        triage_reasons: List of reasons triggering human inspection
    """
    reasons = []

    if flag_critical and predicted_severity is not None and predicted_severity >= critical_severity_threshold:
        reasons.append(f"Critical severity defect detected (S = {predicted_severity:.1f} >= {critical_severity_threshold:.1f} pts)")

    if detector_confidence < min_detector_confidence:
        reasons.append(f"Low detector confidence ({detector_confidence * 100:.1f}% < {min_detector_confidence * 100:.0f}%)")

    if mc_dropout_std > max_mc_std:
        reasons.append(f"High epistemic uncertainty (σ = {mc_dropout_std:.2f} > {max_mc_std:.1f} pts)")

    if conformal_interval_width > max_conformal_width:
        reasons.append(f"Wide conformal interval (width = {conformal_interval_width:.1f} > {max_conformal_width:.1f} pts)")

    if reasons:
        return "HUMAN_REVIEW_REQUIRED", True, reasons

    # Check for Moderate Confidence
    is_moderate = (
        detector_confidence < moderate_detector_confidence or
        mc_dropout_std > moderate_mc_std or
        conformal_interval_width > moderate_conformal_width
    )

    if is_moderate:
        return "MODERATE_CONFIDENCE", False, []

    return "HIGH_CONFIDENCE", False, []


class ConformalPredictionCalibrator:
    """
    Split Conformal Prediction Calibrator for continuous severity estimation.
    Guarantees finite-sample 1-alpha marginal coverage for severity prediction intervals.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)
        self.target_coverage = 1.0 - self.alpha
        self.q_hat: Optional[float] = None
        self.is_calibrated: bool = False
        self.use_normalized_residuals: bool = False

    def calibrate(
        self,
        y_true: np.ndarray,
        y_pred_mean: np.ndarray,
        y_pred_std: Optional[np.ndarray] = None
    ) -> float:
        """
        Computes calibrated non-conformity quantile q_hat on calibration split.
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred_mean = np.asarray(y_pred_mean, dtype=np.float64)
        n = len(y_true)
        if n == 0:
            raise ValueError("Calibration set cannot be empty.")

        residuals = np.abs(y_true - y_pred_mean)

        if y_pred_std is not None:
            y_pred_std = np.asarray(y_pred_std, dtype=np.float64)
            stds = np.clip(y_pred_std, 1e-4, None)
            norm_residuals = residuals / stds
            # Compute finite-sample conformal quantile with ceil((n+1)*(1-alpha))/n
            level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
            self.q_hat = float(np.quantile(norm_residuals, level))
            self.use_normalized_residuals = True
        else:
            level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
            self.q_hat = float(np.quantile(residuals, level))
            self.use_normalized_residuals = False

        self.is_calibrated = True
        return self.q_hat

    def predict_interval(
        self,
        y_pred_mean: float | np.ndarray,
        y_pred_std: Optional[float | np.ndarray] = None,
        min_val: float = 0.0,
        max_val: float = 100.0
    ) -> Tuple[np.ndarray | float, np.ndarray | float]:
        """
        Constructs valid 1-alpha prediction interval [lower, upper].
        """
        if not self.is_calibrated or self.q_hat is None:
            std = y_pred_std if y_pred_std is not None else 5.0
            margin = 1.96 * np.asarray(std)
        else:
            if self.use_normalized_residuals and y_pred_std is not None:
                margin = self.q_hat * np.asarray(y_pred_std)
            else:
                margin = self.q_hat

        mean_arr = np.asarray(y_pred_mean)
        lower = np.clip(mean_arr - margin, min_val, max_val)
        upper = np.clip(mean_arr + margin, min_val, max_val)

        if np.ndim(y_pred_mean) == 0:
            return float(lower), float(upper)
        return lower, upper

    def evaluate_coverage(
        self,
        y_true: np.ndarray,
        y_pred_mean: np.ndarray,
        y_pred_std: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Evaluates empirical coverage and prediction interval statistics on a test set.
        """
        lowers, uppers = self.predict_interval(y_pred_mean, y_pred_std)
        y_true = np.asarray(y_true, dtype=np.float64)
        lowers = np.asarray(lowers, dtype=np.float64)
        uppers = np.asarray(uppers, dtype=np.float64)
        covered = (y_true >= lowers) & (y_true <= uppers)
        widths = uppers - lowers
        return {
            "target_coverage": float(self.target_coverage),
            "empirical_coverage": float(np.mean(covered)),
            "coverage_percentage": round(float(np.mean(covered) * 100.0), 2),
            "mean_interval_width": round(float(np.mean(widths)), 3),
            "median_interval_width": round(float(np.median(widths)), 3),
            "min_interval_width": round(float(np.min(widths)), 3),
            "max_interval_width": round(float(np.max(widths)), 3),
            "std_interval_width": round(float(np.std(widths)), 3),
            "n_samples": int(len(y_true)),
            "n_covered": int(np.sum(covered))
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "alpha": self.alpha,
            "target_coverage": self.target_coverage,
            "q_hat": self.q_hat,
            "is_calibrated": self.is_calibrated,
            "use_normalized_residuals": self.use_normalized_residuals
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def load(self, path: str | Path) -> None:
        p = Path(path)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.alpha = float(data.get("alpha", 0.05))
        self.target_coverage = float(data.get("target_coverage", 0.95))
        self.q_hat = float(data["q_hat"]) if data.get("q_hat") is not None else None
        self.is_calibrated = bool(data.get("is_calibrated", True))
        self.use_normalized_residuals = bool(data.get("use_normalized_residuals", False))


class TemperatureScaler:
    """
    Post-hoc probability calibration via temperature scaling for ordinal classification logits.
    """

    def __init__(self):
        self.temperature: float = 1.0
        self.is_fitted: bool = False

    def fit(self, logits: np.ndarray, labels: np.ndarray) -> float:
        """
        Fits temperature parameter T by minimizing cross-entropy NLL on validation logits.
        """
        logits = np.asarray(logits, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)

        def nll_loss(t_val):
            t = max(t_val[0], 1e-3)
            scaled_logits = logits / t
            max_l = np.max(scaled_logits, axis=-1, keepdims=True)
            log_sum_exp = max_l + np.log(np.sum(np.exp(scaled_logits - max_l), axis=-1, keepdims=True))
            log_probs = scaled_logits - log_sum_exp
            nll = -np.mean(log_probs[np.arange(len(labels)), labels])
            return nll

        res = minimize(nll_loss, [1.5], bounds=[(0.05, 10.0)], method="L-BFGS-B")
        self.temperature = float(res.x[0])
        self.is_fitted = True
        return self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """
        Scales logits by temperature and applies softmax.
        """
        logits = np.asarray(logits, dtype=np.float64)
        t = self.temperature if self.is_fitted else 1.0
        scaled = logits / max(t, 1e-3)
        max_l = np.max(scaled, axis=-1, keepdims=True)
        exp_l = np.exp(scaled - max_l)
        probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
        return probs

    @staticmethod
    def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
        """
        Computes Expected Calibration Error (ECE) across confidence bins.
        """
        probs = np.asarray(probs, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        confidences = np.max(probs, axis=-1)
        predictions = np.argmax(probs, axis=-1)
        accuracies = (predictions == labels)
        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = np.mean(in_bin)
            if prop_in_bin > 0:
                accuracy_in_bin = np.mean(accuracies[in_bin])
                avg_confidence_in_bin = np.mean(confidences[in_bin])
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        return float(ece)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "temperature": self.temperature,
            "is_fitted": self.is_fitted
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)

    def load(self, path: str | Path) -> None:
        p = Path(path)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.temperature = float(data.get("temperature", 1.0))
        self.is_fitted = bool(data.get("is_fitted", True))


class MonteCarloUncertaintyEstimator:
    """
    Epistemic Uncertainty Estimation via Monte Carlo Dropout sampling.
    Estimates predictive mean, variance, standard deviation, and 95% credible/conformal intervals
    for continuous severity predictions and ordinal classification probabilities.
    Integrates multi-factor QC triage evaluation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        n_samples: int = 25,
        uncertainty_threshold: Optional[float] = None,
        conformal_calibrator: Optional[ConformalPredictionCalibrator] = None,
        temperature_scaler: Optional[TemperatureScaler] = None,
        min_det_conf: Optional[float] = None,
        max_conformal_width: Optional[float] = None,
        critical_threshold: Optional[float] = None,
        flag_critical: Optional[bool] = None,
        moderate_mc_std: Optional[float] = None,
        moderate_conformal_width: Optional[float] = None,
        qc_config_path: Optional[str | Path] = None
    ):
        cfg = load_frozen_qc_config(qc_config_path)
        th = cfg.get("thresholds", {})

        self.model = model
        self.n_samples = n_samples
        self.uncertainty_threshold = float(uncertainty_threshold if uncertainty_threshold is not None else th.get("max_mc_std", DEFAULT_MAX_MC_STD))
        self.max_mc_std = self.uncertainty_threshold
        self.max_conformal_width = float(max_conformal_width if max_conformal_width is not None else th.get("max_conformal_width", DEFAULT_MAX_CONFORMAL_WIDTH))
        self.moderate_mc_std = float(moderate_mc_std if moderate_mc_std is not None else th.get("moderate_mc_std", DEFAULT_MODERATE_MC_STD))
        self.moderate_conformal_width = float(moderate_conformal_width if moderate_conformal_width is not None else th.get("moderate_conformal_width", DEFAULT_MODERATE_CONFORMAL_WIDTH))
        self.min_det_conf = float(min_det_conf if min_det_conf is not None else th.get("min_detector_confidence", 0.50))
        self.critical_threshold = float(critical_threshold if critical_threshold is not None else th.get("critical_severity_threshold", DEFAULT_CRITICAL_SEVERITY_THRESHOLD))
        self.critical_severity_threshold = self.critical_threshold
        self.flag_critical = bool(flag_critical if flag_critical is not None else th.get("flag_critical", True))
        self.conformal_calibrator = conformal_calibrator
        self.temperature_scaler = temperature_scaler

    @torch.no_grad()
    def estimate_uncertainty(
        self,
        x: torch.Tensor,
        detector_confidence: float = 1.0,
        tabular_features: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """
        Performs N stochastic forward passes on a single input tensor x (shape: [1, C, H, W]).
        Supports optional tabular_features for multimodal fusion models.
        """
        self.model.eval()

        scores_list = []
        logits_list = []

        for _ in range(self.n_samples):
            if tabular_features is not None:
                score, logits = self.model(x, tabular_features, mode="fused", enable_mc_dropout=True)
            else:
                score, logits = self.model(x, enable_mc_dropout=True)
            scores_list.append(score.cpu().numpy().flatten())
            logits_list.append(logits.cpu().numpy())

        # Shape: (n_samples, 1)
        scores_arr = np.array(scores_list) # [n_samples, 1]
        logits_arr = np.array(logits_list) # [n_samples, 1, n_classes]

        mean_score = float(np.mean(scores_arr, axis=0)[0])
        std_score = float(np.std(scores_arr, axis=0)[0])
        var_score = float(np.var(scores_arr, axis=0)[0])

        raw_lower_95 = float(np.clip(mean_score - 1.96 * std_score, 0.0, 100.0))
        raw_upper_95 = float(np.clip(mean_score + 1.96 * std_score, 0.0, 100.0))

        # Conformal interval
        is_conformal = False
        if self.conformal_calibrator is not None and self.conformal_calibrator.is_calibrated:
            ci_lower, ci_upper = self.conformal_calibrator.predict_interval(mean_score, std_score)
            is_conformal = True
        else:
            ci_lower, ci_upper = raw_lower_95, raw_upper_95

        ci_lower = float(ci_lower)
        ci_upper = float(ci_upper)
        conformal_width = float(ci_upper - ci_lower)

        # Mean logits and calibrated probabilities
        mean_logits = np.mean(logits_arr, axis=0)[0] # [n_classes]
        if self.temperature_scaler is not None and self.temperature_scaler.is_fitted:
            probs = self.temperature_scaler.predict_proba(mean_logits[np.newaxis, :])[0]
        else:
            exp_l = np.exp(mean_logits - np.max(mean_logits))
            probs = exp_l / np.sum(exp_l)

        entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))))
        pred_class_id = int(np.argmax(probs))

        categories = ["Low", "Moderate", "High", "Critical"]
        pred_class_name = categories[pred_class_id] if pred_class_id < len(categories) else "Unknown"

        # Multi-factor QC Triage Evaluation
        qc_status, requires_triage, triage_reasons = evaluate_qc_triage(
            detector_confidence=detector_confidence,
            mc_dropout_std=std_score,
            conformal_interval_width=conformal_width,
            min_detector_confidence=self.min_det_conf,
            max_mc_std=self.uncertainty_threshold,
            max_conformal_width=self.max_conformal_width,
            moderate_mc_std=self.moderate_mc_std,
            moderate_conformal_width=self.moderate_conformal_width,
            predicted_severity=mean_score,
            critical_severity_threshold=self.critical_threshold,
            flag_critical=self.flag_critical
        )

        return {
            "mean_severity_score": mean_score,
            "std_severity_score": std_score,
            "var_severity_score": var_score,
            "raw_mc_ci_95_lower": raw_lower_95,
            "raw_mc_ci_95_upper": raw_upper_95,
            "ci_95_lower": ci_lower,
            "ci_95_upper": ci_upper,
            "conformal_interval_width": conformal_width,
            "is_conformal_calibrated": is_conformal,
            "predicted_class_id": pred_class_id,
            "predicted_class_name": pred_class_name,
            "class_probabilities": probs.tolist(),
            "predictive_entropy": entropy,
            "qc_status": qc_status,
            "triage_status": qc_status,
            "requires_human_triage": requires_triage,
            "triage_reasons": triage_reasons,
            "triage_category": get_triage_category(triage_reasons),
            "all_mc_scores": scores_arr[:, 0].tolist()
        }

    @torch.no_grad()
    def estimate_uncertainty_batch(
        self,
        x_batch: torch.Tensor,
        tabular_features: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """
        Performs N stochastic forward passes on a batch of tensors x_batch (shape: [B, C, H, W]).
        Supports optional tabular_features for multimodal fusion models.
        """
        self.model.eval()
        scores_list = []
        logits_list = []

        for _ in range(self.n_samples):
            if tabular_features is not None:
                score, logits = self.model(x_batch, tabular_features, mode="fused", enable_mc_dropout=True)
            else:
                score, logits = self.model(x_batch, enable_mc_dropout=True)
            scores_list.append(score.cpu().numpy())
            logits_list.append(logits.cpu().numpy())

        # Shape: (n_samples, batch_size)
        scores_arr = np.array(scores_list) # [n_samples, B]
        logits_arr = np.array(logits_list) # [n_samples, B, n_classes]

        mean_scores = np.mean(scores_arr, axis=0) # [B]
        std_scores = np.std(scores_arr, axis=0)   # [B]
        var_scores = np.var(scores_arr, axis=0)   # [B]

        raw_lowers = np.clip(mean_scores - 1.96 * std_scores, 0.0, 100.0)
        raw_uppers = np.clip(mean_scores + 1.96 * std_scores, 0.0, 100.0)

        if self.conformal_calibrator is not None and self.conformal_calibrator.is_calibrated:
            conf_lowers, conf_uppers = self.conformal_calibrator.predict_interval(mean_scores, std_scores)
        else:
            conf_lowers, conf_uppers = raw_lowers, raw_uppers

        conf_widths = conf_uppers - conf_lowers
        mean_logits = np.mean(logits_arr, axis=0) # [B, n_classes]

        if self.temperature_scaler is not None and self.temperature_scaler.is_fitted:
            probs = self.temperature_scaler.predict_proba(mean_logits)
        else:
            max_l = np.max(mean_logits, axis=-1, keepdims=True)
            exp_l = np.exp(mean_logits - max_l)
            probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

        pred_class_ids = np.argmax(probs, axis=-1)
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=-1)

        triage_flags = (
            (std_scores > self.uncertainty_threshold) |
            (conf_widths > self.max_conformal_width) |
            (entropy > 1.1)
        )
        if self.flag_critical:
            triage_flags = triage_flags | (mean_scores >= self.critical_threshold)

        return {
            "mean_severity_scores": mean_scores,
            "std_severity_scores": std_scores,
            "var_severity_scores": var_scores,
            "raw_mc_ci_95_lowers": raw_lowers,
            "raw_mc_ci_95_uppers": raw_uppers,
            "ci_95_lowers": conf_lowers,
            "ci_95_uppers": conf_uppers,
            "conformal_interval_widths": conf_widths,
            "predicted_class_ids": pred_class_ids,
            "mean_logits": mean_logits,
            "class_probabilities": probs,
            "predictive_entropies": entropy,
            "requires_human_triage": triage_flags
        }
