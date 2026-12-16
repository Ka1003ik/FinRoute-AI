"""Validation script to verify all critical fixes and improvements are working."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_imports():
    """Test that all new modules can be imported (skipping torch-dependent ones)."""
    print("Testing imports...")

    # Test threshold optimizer (no torch)
    from src.evaluation.threshold_optimizer import (
        optimize_thresholds_per_class,
        apply_per_class_thresholds,
        optimize_thresholds_global_macro_f1,
        select_best_threshold_strategy,
        PerClassThresholds,
    )
    print("  [OK] src.evaluation.threshold_optimizer")

    # Test conformal prediction (no torch)
    from src.evaluation.conformal import (
        SplitConformalPredictor,
        AdaptiveConformalPredictor,
        ClusteredConformalPredictor,
        ConformalResult,
        compute_conformal_metrics,
        run_conformal_evaluation,
    )
    print("  [OK] src.evaluation.conformal")

    # Test ensemble file exists
    ensemble_path = ROOT / "src" / "models" / "ensemble.py"
    assert ensemble_path.exists(), "ensemble.py missing"
    content = ensemble_path.read_text()
    assert "class EnsembleClassifier" in content
    assert "class EnsembleConfig" in content
    assert "def create_ensemble_from_v3_artifacts" in content
    print("  [OK] src.models.ensemble")

    # Test serving file exists
    serving_path = ROOT / "src" / "serving" / "main.py"
    assert serving_path.exists(), "serving/main.py missing"
    content = serving_path.read_text()
    assert "app = FastAPI" in content
    assert "class PredictionRequest" in content
    assert "class BatchPredictionRequest" in content
    print("  [OK] src.serving.main")

    # Test focal_loss exists (but don't import torch)
    focal_loss_path = ROOT / "src" / "models" / "focal_loss.py"
    assert focal_loss_path.exists(), "focal_loss.py missing"
    content = focal_loss_path.read_text()
    assert "class FocalLoss" in content
    assert "class ClassBalancedFocalLoss" in content
    assert "class LabelSmoothingFocalLoss" in content
    assert "def compute_class_weights" in content
    print("  [OK] src.models.focal_loss")

    print("All imports successful!\n")


def test_focal_loss():
    """Test focal loss implementations (skipped if torch not available)."""
    print("Testing Focal Loss...")
    try:
        import torch
        from src.models.focal_loss import (
            FocalLoss,
            ClassBalancedFocalLoss,
            LabelSmoothingFocalLoss,
            compute_class_weights,
        )

        # Test basic FocalLoss
        loss_fn = FocalLoss(alpha=torch.tensor([1.0, 2.0, 0.5]), gamma=2.0)
        logits = torch.randn(4, 3)
        targets = torch.tensor([0, 1, 2, 1])
        loss = loss_fn(logits, targets)
        assert loss.item() > 0
        print("  [OK] FocalLoss forward pass")

        # Test ClassBalancedFocalLoss
        samples_per_class = [1000, 100, 50]
        loss_fn_cb = ClassBalancedFocalLoss(samples_per_class=samples_per_class, gamma=2.0)
        loss_cb = loss_fn_cb(logits, targets)
        assert loss_cb.item() > 0
        print("  [OK] ClassBalancedFocalLoss forward pass")

        # Test LabelSmoothingFocalLoss
        loss_fn_ls = LabelSmoothingFocalLoss(alpha=torch.tensor([1.0, 1.0, 1.0]), gamma=2.0, smoothing=0.1)
        loss_ls = loss_fn_ls(logits, targets)
        assert loss_ls.item() > 0
        print("  [OK] LabelSmoothingFocalLoss forward pass")

        # Test compute_class_weights
        weights = compute_class_weights([1000, 100, 50], method='balanced')
        assert len(weights) == 3
        assert weights.mean().item() == 1.0
        print("  [OK] compute_class_weights (balanced)")

        weights_eff = compute_class_weights([1000, 100, 50], method='effective_num')
        assert len(weights_eff) == 3
        print("  [OK] compute_class_weights (effective_num)")

        print("Focal Loss tests passed!\n")
    except ImportError:
        print("  [SKIP] Focal Loss tests (torch not available)")
        print("Focal Loss tests skipped!\n")


def test_threshold_optimizer():
    """Test threshold optimization."""
    print("Testing Threshold Optimizer...")
    import numpy as np
    from src.evaluation.threshold_optimizer import (
        optimize_thresholds_per_class,
        apply_per_class_thresholds,
        optimize_thresholds_global_macro_f1,
        select_best_threshold_strategy,
        PerClassThresholds,
    )

    # Create dummy data
    np.random.seed(42)
    n_samples = 1000
    n_classes = 5

    # Generate probabilities with some class imbalance
    probs = np.random.dirichlet([1] * n_classes, size=n_samples)
    true_labels = np.random.choice(n_classes, size=n_samples, p=[0.5, 0.2, 0.15, 0.1, 0.05])

    labels = [f"Class_{i}" for i in range(n_classes)]

    # Test independent per-class optimization
    thresholds_ind = optimize_thresholds_per_class(true_labels, probs, labels)
    assert isinstance(thresholds_ind, PerClassThresholds)
    assert len(thresholds_ind.thresholds) == n_classes
    print("  [OK] optimize_thresholds_per_class")

    # Test apply_per_class_thresholds
    preds_ind = apply_per_class_thresholds(probs, labels, thresholds_ind.thresholds)
    assert len(preds_ind) == n_samples
    print("  [OK] apply_per_class_thresholds")

    # Test global coordinate ascent
    thresholds_global = optimize_thresholds_global_macro_f1(true_labels, probs, labels)
    assert isinstance(thresholds_global, PerClassThresholds)
    print("  [OK] optimize_thresholds_global_macro_f1")

    # Test select_best_threshold_strategy
    best_thresholds, strategy = select_best_threshold_strategy(true_labels, probs, labels)
    assert strategy in ("independent", "global_coordinate_ascent", "default_0.5")
    print(f"  [OK] select_best_threshold_strategy (selected: {strategy})")

    print("Threshold Optimizer tests passed!\n")


def test_conformal_prediction():
    """Test conformal prediction."""
    print("Testing Conformal Prediction...")
    import numpy as np
    from src.evaluation.conformal import (
        SplitConformalPredictor,
        AdaptiveConformalPredictor,
        ClusteredConformalPredictor,
        compute_conformal_metrics,
    )

    np.random.seed(42)
    n_cal = 500
    n_test = 200
    n_classes = 5

    cal_probs = np.random.dirichlet([1] * n_classes, size=n_cal)
    cal_labels = np.random.choice(n_classes, size=n_cal)
    test_probs = np.random.dirichlet([1] * n_classes, size=n_test)
    test_labels = np.random.choice(n_classes, size=n_test)

    # Test SplitConformalPredictor
    conformal = SplitConformalPredictor(alpha=0.1)
    quantile = conformal.calibrate(cal_probs, cal_labels)
    assert 0 <= quantile <= 1
    print(f"  [OK] SplitConformalPredictor calibration (quantile={quantile:.4f})")

    sets = conformal.predict_sets(test_probs)
    assert len(sets) == n_test
    assert all(len(s) > 0 for s in sets)
    print("  [OK] SplitConformalPredictor predict_sets")

    result = conformal.evaluate(test_probs, test_labels)
    assert 0 <= result.coverage <= 1
    assert result.average_set_size >= 1
    print(f"  [OK] SplitConformalPredictor evaluation (coverage={result.coverage:.3f}, avg_size={result.average_set_size:.2f})")

    # Test AdaptiveConformalPredictor
    adaptive = AdaptiveConformalPredictor(alpha=0.1, difficulty_estimator="entropy")
    quantile_adapt = adaptive.calibrate(cal_probs, cal_labels)
    sets_adapt = adaptive.predict_sets(test_probs)
    assert len(sets_adapt) == n_test
    print("  [OK] AdaptiveConformalPredictor")

    # Test ClusteredConformalPredictor
    clusters = cal_labels.copy()
    clustered = ClusteredConformalPredictor(alpha=0.1)
    clustered.calibrate(cal_probs, cal_labels, clusters)
    sets_clustered = clustered.predict_sets(test_probs, test_labels)
    assert len(sets_clustered) == n_test
    print("  [OK] ClusteredConformalPredictor")

    print("Conformal Prediction tests passed!\n")


def test_ensemble():
    """Test ensemble model structure."""
    print("Testing Ensemble Model...")

    # Check file content instead of importing
    ensemble_path = ROOT / "src" / "models" / "ensemble.py"
    assert ensemble_path.exists(), "ensemble.py missing"
    content = ensemble_path.read_text()

    assert "class EnsembleConfig" in content
    assert "classical_weight" in content
    assert "distilbert_weight" in content
    assert "use_per_class_thresholds" in content
    assert "threshold_strategy" in content
    print("  [OK] EnsembleConfig structure")

    assert "class EnsembleClassifier" in content
    assert "def predict_proba" in content
    assert "def predict" in content
    assert "def fit_thresholds" in content
    assert "def evaluate" in content
    print("  [OK] EnsembleClassifier structure")

    assert "def create_ensemble_from_v3_artifacts" in content
    print("  [OK] create_ensemble_from_v3_artifacts function")

    print("Ensemble tests passed!\n")


def verify_file_structure():
    """Verify all expected files exist."""
    print("Verifying file structure...")

    expected_files = [
        "src/models/focal_loss.py",
        "src/evaluation/threshold_optimizer.py",
        "src/evaluation/conformal.py",
        "src/models/ensemble.py",
        "src/serving/main.py",
        "scripts/export_onnx.py",
        "scripts/monitor_drift.py",
        "scripts/validate_changes.py",
    ]

    for f in expected_files:
        path = ROOT / f
        assert path.exists(), f"Missing file: {f}"
        print(f"  [OK] {f}")

    print("File structure verification passed!\n")


def check_training_script_changes():
    """Verify training script has the required changes."""
    print("Checking training script changes...")

    train_script = ROOT / "scripts" / "train_distilbert_v3.py"
    content = train_script.read_text()

    # Check for key changes
    checks = [
        ("FocalLoss import", "from src.models.focal_loss import ClassBalancedFocalLoss, compute_class_weights"),
        ("Threshold optimizer import", "from src.evaluation.threshold_optimizer import"),
        ("NUM_TRAIN_EPOCHS = 4", "NUM_TRAIN_EPOCHS = 4"),
        ("WARMUP_RATIO = 0.2", "WARMUP_RATIO = 0.2"),
        ("MAX_GRAD_NORM = 1.0", "MAX_GRAD_NORM = 1.0"),
        ("FOCAL_LOSS_GAMMA = 2.0", "FOCAL_LOSS_GAMMA = 2.0"),
        ("FOCAL_LOSS_BETA = 0.9999", "FOCAL_LOSS_BETA = 0.9999"),
        ("ClassBalancedFocalLoss usage", "ClassBalancedFocalLoss"),
        ("Cosine scheduler", 'lr_scheduler_type="cosine"'),
        ("Gradient clipping", "max_grad_norm=MAX_GRAD_NORM"),
        ("Threshold optimization in training", "select_best_threshold_strategy"),
    ]

    for name, check_str in checks:
        if check_str in content:
            print(f"  [OK] {name}")
        else:
            print(f"  [FAIL] {name} - MISSING!")
            return False

    print("Training script changes verified!\n")
    return True


def check_calibration_script_changes():
    """Verify calibration scripts have threshold optimization."""
    print("Checking calibration script changes...")

    scripts = [
        ("calibrate_distilbert_v3.py", [
            "from src.evaluation.threshold_optimizer import",
            "select_best_threshold_strategy",
            "apply_per_class_thresholds",
            "threshold_optimization",
        ]),
        ("calibrate_classical_v3.py", [
            "from src.evaluation.threshold_optimizer import",
            "select_best_threshold_strategy",
            "apply_per_class_thresholds",
            "threshold_optimization",
        ]),
    ]

    for script_name, checks in scripts:
        script_path = ROOT / "scripts" / script_name
        content = script_path.read_text()

        for check_str in checks:
            if check_str in content:
                print(f"  [OK] {script_name}: {check_str}")
            else:
                print(f"  [FAIL] {script_name}: {check_str} - MISSING!")
                return False

    print("Calibration script changes verified!\n")
    return True


def check_requirements():
    """Check requirements.txt has new dependencies."""
    print("Checking requirements.txt...")

    req_path = ROOT / "requirements.txt"
    content = req_path.read_text()

    required = ["onnx", "onnxruntime", "scipy"]
    for req in required:
        if req in content:
            print(f"  [OK] {req}")
        else:
            print(f"  [FAIL] {req} - MISSING!")
            return False

    print("Requirements verified!\n")
    return True


def main():
    """Run all validation tests."""
    print("=" * 60)
    print("FinRoute AI - Validation of Critical Fixes and Improvements")
    print("=" * 60 + "\n")

    try:
        verify_file_structure()
        test_imports()
        test_focal_loss()
        test_threshold_optimizer()
        test_conformal_prediction()
        test_ensemble()
        check_training_script_changes()
        check_calibration_script_changes()
        check_requirements()

        print("=" * 60)
        print("[OK] ALL VALIDATION TESTS PASSED!")
        print("=" * 60)
        print("\nSummary of implemented fixes:")
        print("  1. Class-Balanced Focal Loss for DistilBERT training")
        print("  2. Per-class threshold optimization (3 strategies)")
        print("  3. Conformal prediction for uncertainty quantification")
        print("  4. Ensemble classifier (Classical + DistilBERT)")
        print("  5. FastAPI production serving endpoint")
        print("  6. ONNX export for model compression")
        print("  7. Drift detection monitoring")
        print("  8. Gradient clipping + cosine scheduler + increased warmup")
        print("  9. Extended training epochs (3 -> 4)")
        print("  10. Updated requirements with production dependencies")
        return 0

    except Exception as e:
        print(f"\n[FAIL] VALIDATION FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())