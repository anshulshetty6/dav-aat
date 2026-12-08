"""Phase 3 pipeline runner: feature engineering, training, evaluation, and reporting."""

from __future__ import annotations

from src.config import REPORTS_DIR
from src.feature_engineering import create_subject_splits, load_clean_datasets
from src.model_evaluation import (
    compute_aggregated_feature_importances,
    evaluate_all_models,
    generate_ml_report,
    plot_actual_vs_predicted_and_residuals,
    plot_classification_comparison_and_cms,
    plot_feature_importance_comparison,
    plot_regression_comparison,
)
from src.model_training import save_model_manifest, train_subject_models


def main() -> None:
    print("1. Loading cleaned datasets from data/processed/...")
    datasets = load_clean_datasets()

    print("2. Creating fixed 80/20 splits (stratified for classification, random_state=42)...")
    splits_map = {
        subj: create_subject_splits(subj, df) for subj, df in datasets.items()
    }

    print("3. Training regression & classification pipelines (5-fold CV on training sets)...")
    all_records = []
    for subj, splits in splits_map.items():
        all_records.extend(train_subject_models(splits))

    manifest_path = save_model_manifest(all_records)
    print(f"   Saved trained models and manifest to {manifest_path}")

    print("4. Evaluating models on held-out 20% test sets...")
    comparison_df, predictions_store = evaluate_all_models(splits_map, all_records)
    print(f"   Saved model comparison table to {REPORTS_DIR / 'model_comparison.csv'}")

    print("5. Extracting aggregated feature importances...")
    rf_importances = compute_aggregated_feature_importances(
        all_records, model_slug="random_forest_regressor"
    )
    gb_importances = compute_aggregated_feature_importances(
        all_records, model_slug="gradient_boosting_regressor"
    )

    print("6. Generating Phase 3 visualizations in outputs/graphs/...")
    g_reg_comp = plot_regression_comparison(comparison_df)
    g_actual_pred, g_residuals = plot_actual_vs_predicted_and_residuals(
        all_records, predictions_store
    )
    g_cls_list = plot_classification_comparison_and_cms(comparison_df, predictions_store)
    g_feat_imp = plot_feature_importance_comparison(rf_importances)

    graph_names = [
        g_reg_comp,
        g_actual_pred,
        g_residuals,
        *g_cls_list,
        g_feat_imp,
    ]

    print("7. Writing ML report to outputs/reports/ml_report.md...")
    report_path = generate_ml_report(
        comparison_df=comparison_df,
        rf_importances=rf_importances,
        gb_importances=gb_importances,
        manifest_path=manifest_path,
        graph_names=graph_names,
    )
    print(f"Done. ML report written to {report_path}")


if __name__ == "__main__":
    main()
