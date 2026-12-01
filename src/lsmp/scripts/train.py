# ============================================================================
# file: src/lsmp/scripts/train.py
# Description: Production Training Script for LSMP 2-Stage Cascade AI Engine.
#              Fits Isolation Forest & One-Class SVM on pure benign baseline data,
#              evaluates comprehensive metrics, registers model catalog,
#              and exports detailed scientific benchmark metrics to Database.
# ============================================================================

import os
import sys
import time
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(BASE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "src"))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from lsmp.common.constants import FEATURE_COLUMNS, LABEL_NORMAL, LABEL_ANOMALY
from lsmp.common.logger import setup_logger
from lsmp.feature_engineering.feature_pipeline import FeaturePipeline
from lsmp.models.cascade_model import CascadeModel
from lsmp.models.registry import ModelRegistry
from lsmp.evaluation.metrics import compute_classification_metrics, compute_confusion_matrix_df
from lsmp.io.data_loader import DataLoader

logger = setup_logger(__name__)


def run_training(
    dataset_path: str | Path | None = None,
    source: str = "cicids2017",
    model_version: str = "cascade-v1.0",
    test_size: float = 0.3,
    do_grid_search: bool = False,
) -> dict:
    """Executes the production Cascade Model training, evaluation, and DB registration pipeline."""
    print("=" * 80)
    print(f"🚀 LSMP AI ENGINE — PRODUCTION MODEL TRAINING PIPELINE ({model_version})")
    print("=" * 80)

    from lsmp.common.constants import LABEL_NORMAL_ALIASES, LABEL_ANOMALY_ALIASES

    # 1. Load Dataset (Directory-first: automatically discovers pre-split files)
    if dataset_path:
        input_path = Path(dataset_path).resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"[DATA ERROR] Specified dataset path does not exist: {input_path}")

        split_dir = DataLoader.resolve_split_directory(input_path, base_dir=BASE_DIR)
        if split_dir is not None:
            train_df, val_df, test_df, _ = DataLoader.load_split_directory(split_dir, optimize=False)
            dataset_source = f"{split_dir} (pre-split directory)"
        elif input_path.is_dir():
            raise FileNotFoundError(
                f"Split directory {input_path} must contain test.csv and either train_benign.csv or train.csv."
            )
        else:
            logger.info(f"Loading standalone dataset CSV from [DATA]: {input_path}...")
            df_full = pd.read_csv(input_path)
            dataset_source = str(input_path)
            tr, va, te = DataLoader.temporal_split_df(df_full, frac=(0.6, 0.2, 0.2))
            tr_lbl = tr["label"].astype(str).str.strip().str.lower() if "label" in tr.columns else pd.Series("normal", index=tr.index)
            train_df = tr[tr_lbl.isin(LABEL_NORMAL_ALIASES)].reset_index(drop=True)
            val_df = va.reset_index(drop=True)
            test_df = te.reset_index(drop=True)
    else:
        if source not in {"cicids2017", "loghub"}:
            raise ValueError("source must be one of: cicids2017, loghub")

        candidate_dirs = [
            BASE_DIR / "data" / "processed" / "source_splits" / source,
            BASE_DIR / "data" / "processed" / source,
            BASE_DIR / "data" / "train_test_split",
        ]
        split_dir = next((d for d in candidate_dirs if DataLoader.has_split_files(d)), None)

        if split_dir is not None:
            train_df, val_df, test_df, _ = DataLoader.load_split_directory(split_dir, optimize=False)
            dataset_source = f"{split_dir} (pre-split directory)"
        else:
            fallback_csvs = [
                BASE_DIR / "data" / "processed" / "source_splits" / source / f"{source}_dataset.csv",
                BASE_DIR / "data" / "processed" / source / f"{source}_dataset.csv",
                BASE_DIR / "data" / "processed" / "dataset.csv",
            ]
            full_dataset_path = next((p for p in fallback_csvs if p.exists()), None)
            if full_dataset_path is None:
                raise FileNotFoundError(
                    f"[DATA ERROR] No pre-split directory or dataset CSV found under {BASE_DIR / 'data'}. "
                    "Pass --dataset <split_dir> or prepare the dataset first."
                )
            logger.info(f"Loading fallback dataset from [DATA]: {full_dataset_path}...")
            df_full = pd.read_csv(full_dataset_path)
            dataset_source = str(full_dataset_path)
            tr, va, te = DataLoader.temporal_split_df(df_full, frac=(0.6, 0.2, 0.2))
            tr_lbl = tr["label"].astype(str).str.strip().str.lower() if "label" in tr.columns else pd.Series("normal", index=tr.index)
            train_df = tr[tr_lbl.isin(LABEL_NORMAL_ALIASES)].reset_index(drop=True)
            val_df = va.reset_index(drop=True)
            test_df = te.reset_index(drop=True)

    # Standardize label aliases and apply Policy A2 (isolate unknowns)
    for df_split in [train_df, val_df, test_df]:
        if not df_split.empty and "label" in df_split.columns:
            s_lbl = df_split["label"].astype(str).str.strip().str.lower()
            df_split.loc[s_lbl.isin(LABEL_NORMAL_ALIASES), "label"] = LABEL_NORMAL
            df_split.loc[s_lbl.isin(LABEL_ANOMALY_ALIASES), "label"] = LABEL_ANOMALY

    train_df = DataLoader.optimize_dtypes(train_df)
    test_df = DataLoader.optimize_dtypes(test_df)
    if not val_df.empty:
        val_df = DataLoader.optimize_dtypes(val_df)

    if train_df.empty:
        raise ValueError(
            "No benign samples are available in the training partition. "
            "Refusing to fit novelty detectors on attack data."
        )

    total_samples = len(train_df) + len(test_df) + (len(val_df) if not val_df.empty else 0)
    logger.info(f"Dataset summary: Total={total_samples:,} | Train (Pure Benign 60%)={len(train_df):,} | Val (20%)={len(val_df):,} | Test (20%)={len(test_df):,}")

    # 3. Fit Feature Pipeline Scaler
    feat_pipeline = FeaturePipeline()
    X_train_scaled = feat_pipeline.fit_transform(train_df)
    X_test_scaled = feat_pipeline.transform(test_df)
    X_val_scaled = feat_pipeline.transform(val_df) if not val_df.empty else None
    y_val = val_df["label"].values if not val_df.empty else None

    # 4. Initialize & Train 2-Stage Cascade Model
    from lsmp.common.config_loader import config
    cfg_cascade = dict(config.cascade_params) if (config and hasattr(config, "cascade_params")) else {}
    thresh_pct = float(cfg_cascade.get("threshold_percentile", 80.0))
    cfg_cascade["model_version"] = model_version
    threshold_cfg = getattr(config, "_raw_model_config", {}).get("threshold", {}) if config else {}
    threshold_criterion = str(threshold_cfg.get("criterion", "fpr_budget"))
    max_fpr = float(threshold_cfg.get("max_fpr", 0.02))

    if do_grid_search:
        logger.info("Executing Grid Search hyperparameter tuning with validation set...")
        from lsmp.models.hyperparameter_search import HyperparameterSearch
        search = HyperparameterSearch()
        search_res = search.search(
            X_train_scaled,
            train_df["label"].values,
            X_val=X_val_scaled,
            y_val=y_val,
        )
        cascade_model = CascadeModel(
            iforest_params=search_res.get("iforest_params", {}),
            ocsvm_params=search_res.get("ocsvm_params", {}),
            gate_rate=search_res.get("gate_rate", cfg_cascade.get("gate_rate", 0.20)),
            w_stage1=search_res.get("w_stage1", cfg_cascade.get("w_stage1", 0.40)),
            cascade_params=cfg_cascade
        )
    else:
        cascade_model = CascadeModel(
            gate_rate=cfg_cascade.get("gate_rate", 0.20),
            w_stage1=cfg_cascade.get("w_stage1", 0.40),
            cascade_params=cfg_cascade
        )

    t0 = time.time()
    cascade_model.fit(
        X_train_scaled,
        train_df["label"].values,
        X_val=X_val_scaled,
        y_val=y_val,
        criterion=threshold_criterion,
        max_fpr=max_fpr,
    )
    fit_time = time.time() - t0

    # 5. Predict & Benchmark Inference Performance
    t_inf_start = time.time()
    preds = cascade_model.predict(X_test_scaled)
    scores = cascade_model.score(X_test_scaled)
    inf_time = time.time() - t_inf_start

    eps = len(test_df) / max(inf_time, 1e-5)
    latency_ms_avg = (inf_time / len(test_df)) * 1000.0

    ram_mb = 0.0
    try:
        import psutil
        process = psutil.Process(os.getpid())
        ram_mb = process.memory_info().rss / (1024 * 1024)
    except Exception as e:
        logger.debug(f"Could not measure process RAM usage: {e}")

    # 6. Compute Comprehensive Research Metrics
    y_true = test_df["label"].values
    metrics = compute_classification_metrics(y_true, preds, y_score=scores)
    metrics["dataset_source"] = dataset_source
    metrics["total_samples"] = total_samples
    metrics["train_samples"] = len(train_df)
    metrics["val_samples"] = len(val_df) if not val_df.empty else 0
    metrics["test_samples"] = len(test_df)
    metrics["training_time_sec"] = round(fit_time, 4)
    metrics["throughput_events_per_sec"] = round(eps, 2)
    metrics["latency_ms_avg"] = round(latency_ms_avg, 4)

    # 7. Register Artifacts & Catalog Version (Overwrites if version tag exists)
    registry_dir = BASE_DIR / "models_store"
    registry = ModelRegistry(registry_dir=str(registry_dir))
    registered_version = registry.register_model(cascade_model, metrics=metrics)
    pipeline_path = registry_dir / registered_version / "feature_pipeline.joblib"
    feat_pipeline.save(str(pipeline_path))
    registry.refresh_artifact_manifest(registered_version)

    # 8. Export Detailed Research Metrics to Database Table
    try:
        from lsmp.io.db_client import DBClient
        db_client = DBClient()
        if db_client.db_url:
            db_written = db_client.write_evaluation_metrics(
                run_id=f"train_{registered_version}",
                model_config_name="cascade_iforest_ocsvm",
                dataset_split=source if not dataset_path else "custom_dataset",
                precision=metrics.get("precision", 0.0),
                recall=metrics.get("recall", 0.0),
                f1=metrics.get("f1_score", 0.0),
                fpr=metrics.get("false_positive_rate", 0.0),
                roc_auc=metrics.get("roc_auc", 0.5),
                latency_ms_avg=latency_ms_avg,
                throughput_events_per_sec=eps,
                ram_usage_mb=ram_mb,
                hyperparameters=getattr(cascade_model, "cascade_params", {}),
                model_version=registered_version,
            )
            if db_written:
                logger.info(
                    f"Successfully exported research evaluation metrics for "
                    f"'{registered_version}' to Database."
                )
            else:
                logger.warning(
                    f"Model '{registered_version}' was saved, but research "
                    "evaluation metrics were not written to the database."
                )
    except Exception as db_err:
        logger.warning(f"Could not record model metrics to DB: {db_err}")

    print("\n" + "=" * 80)
    print(f"🎯 PRODUCTION TRAINING COMPLETED SUCCESSFULLY (Version: {registered_version})")
    print("=" * 80)
    print(f"  • Accuracy:              {metrics['accuracy'] * 100:.2f}%")
    print(f"  • Precision:             {metrics['precision'] * 100:.2f}%")
    print(f"  • Recall (Sensitivity):  {metrics['recall'] * 100:.2f}%")
    print(f"  • F1-Score:              {metrics['f1_score'] * 100:.2f}%")
    print(f"  • ROC-AUC Score:         {metrics.get('roc_auc', 0.5):.4f}")
    print(f"  • False Positive Rate:   {metrics['false_positive_rate'] * 100:.2f}%")
    print(f"  • Training Time:         {fit_time:.2f} seconds")
    print(f"  • Throughput:            {eps:,.1f} events/sec")
    print(f"  • Model Location:        models_store/{registered_version}/")
    print("=" * 80)

    return metrics


def main():
    parser = argparse.ArgumentParser(description="LSMP Production AI Cascade Model Training Script")
    parser.add_argument("--dataset", "-f", type=str, default=None, help="[DATA] Path to pre-split dataset directory (e.g. data/train_test_split) or standalone CSV")
    parser.add_argument("--source", choices=("cicids2017", "loghub"), default="cicids2017",
                        help="Prepared source to benchmark when --dataset is not supplied")
    parser.add_argument("--model-version", "-v", type=str, default="cascade-v1.0", help="Model version identifier to register")
    parser.add_argument("--test-size", "-s", type=float, default=0.3, help="Test dataset split ratio (default: 0.3)")
    parser.add_argument("--grid-search", "-g", action="store_true", help="Execute hyperparameter GridSearch tuning before fitting")
    args = parser.parse_args()

    run_training(
        dataset_path=args.dataset,
        source=args.source,
        model_version=args.model_version,
        test_size=args.test_size,
        do_grid_search=args.grid_search,
    )


if __name__ == "__main__":
    main()
