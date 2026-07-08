"""
train_model.py — Train and evaluate the Random Forest attrition risk model.

Model specification (SRS §7.3):
    - Target: attrition_flag (binary: 1 = left, 0 = stayed)
    - Split: 80/20 train/test, stratified on Attrition, random_state=42
    - Model: RandomForestClassifier(n_estimators=200, max_depth=10,
             class_weight='balanced', random_state=42)
    - Evaluation: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
    - Feature importance: top 15 features plotted; OverTime rank reported
    - Classification report saved to outputs/model_evaluation.txt

Returns the trained model for use by risk_scoring.py.
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    RANDOM_SEED,
    RF_N_ESTIMATORS,
    RF_MAX_DEPTH,
    RF_CLASS_WEIGHT,
    OUTPUTS_DIR,
    EDA_CHARTS_DIR,
)


def train_model(X: pd.DataFrame, y: pd.Series):
    """
    Train the Random Forest classifier and evaluate on a test set.

    Args:
        X: Feature matrix
        y: Target vector (attrition_flag)

    Returns:
        model: Trained RandomForestClassifier
        X_train, X_test, y_train, y_test: Train/test splits
    """
    print("=" * 60)
    print("  PHASE 5b: MODEL TRAINING & EVALUATION")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # Step 1: Train/test split (SRS §3: 80/20, stratified, random_state=42)
    # -----------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    print(f"[OK] Train/test split:")
    print(f"     Train: {X_train.shape[0]} samples ({y_train.sum()} positive)")
    print(f"     Test:  {X_test.shape[0]} samples ({y_test.sum()} positive)")

    # -----------------------------------------------------------------------
    # Step 2: Train RandomForestClassifier (SRS §7.3)
    # -----------------------------------------------------------------------
    model = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        class_weight=RF_CLASS_WEIGHT,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    print(f"\n[INFO] Training RandomForestClassifier...")
    print(f"       n_estimators={RF_N_ESTIMATORS}, max_depth={RF_MAX_DEPTH}")
    print(f"       class_weight='{RF_CLASS_WEIGHT}', random_state={RANDOM_SEED}")

    model.fit(X_train, y_train)
    print("[OK] Model trained successfully.")

    # -----------------------------------------------------------------------
    # Step 3: Evaluate on test set
    # -----------------------------------------------------------------------
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    print(f"\n[OK] Test Set Evaluation:")
    print(f"     Accuracy:  {acc:.4f}")
    print(f"     Precision: {prec:.4f}")
    print(f"     Recall:    {rec:.4f}")
    print(f"     F1-Score:  {f1:.4f}")
    print(f"     ROC-AUC:   {roc_auc:.4f}")

    # Classification report
    cls_report = classification_report(y_test, y_pred, target_names=["Stayed", "Left"])
    print(f"\n{cls_report}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # -----------------------------------------------------------------------
    # Step 4: Save evaluation results (SRS §7.3)
    # -----------------------------------------------------------------------
    eval_path = OUTPUTS_DIR / "model_evaluation.txt"
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write("Random Forest Attrition Risk Model — Evaluation Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Model: RandomForestClassifier\n")
        f.write(f"  n_estimators = {RF_N_ESTIMATORS}\n")
        f.write(f"  max_depth = {RF_MAX_DEPTH}\n")
        f.write(f"  class_weight = '{RF_CLASS_WEIGHT}'\n")
        f.write(f"  random_state = {RANDOM_SEED}\n\n")
        f.write(f"Train/Test Split: 80/20, stratified on attrition_flag\n")
        f.write(f"  Train samples: {X_train.shape[0]} ({y_train.sum()} positive)\n")
        f.write(f"  Test samples:  {X_test.shape[0]} ({y_test.sum()} positive)\n\n")
        f.write(f"Test Set Metrics:\n")
        f.write(f"  Accuracy:  {acc:.4f}\n")
        f.write(f"  Precision: {prec:.4f}\n")
        f.write(f"  Recall:    {rec:.4f}\n")
        f.write(f"  F1-Score:  {f1:.4f}\n")
        f.write(f"  ROC-AUC:   {roc_auc:.4f}\n\n")
        f.write(f"Classification Report:\n{cls_report}\n\n")
        f.write(f"Confusion Matrix:\n{cm}\n")
        f.write(f"  (Rows = Actual, Columns = Predicted)\n")
        f.write(f"  [[TN  FP]\n   [FN  TP]]\n")

    print(f"[OK] Evaluation report saved: {eval_path.name}")

    # -----------------------------------------------------------------------
    # Step 5: Feature importance plot (SRS §7.3)
    # -----------------------------------------------------------------------
    _plot_feature_importance(model, X.columns.tolist(), eval_path)

    # -----------------------------------------------------------------------
    # Step 6: Confusion matrix plot
    # -----------------------------------------------------------------------
    _plot_confusion_matrix(cm)

    return model, X_train, X_test, y_train, y_test


def _plot_feature_importance(model, feature_names: list, eval_path: Path):
    """
    Plot top 15 features by importance and report OverTime rank (SRS §7.3).
    """
    importances = model.feature_importances_
    feat_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False)

    # Find OverTime rank
    # OverTime might appear as 'over_time' in the feature list
    overtime_features = feat_imp[
        feat_imp["feature"].str.lower().str.contains("over_time")
    ]
    if not overtime_features.empty:
        ot_rank = feat_imp.index.get_loc(overtime_features.index[0]) + 1
        ot_importance = overtime_features.iloc[0]["importance"]
        print(f"\n[OK] OverTime feature importance rank: #{ot_rank}")
        print(f"     OverTime importance value: {ot_importance:.4f}")

        # Append to evaluation report
        with open(eval_path, "a", encoding="utf-8") as f:
            f.write(f"\nOverTime Feature Importance:\n")
            f.write(f"  Rank: #{ot_rank} out of {len(feature_names)} features\n")
            f.write(f"  Importance: {ot_importance:.4f}\n")
    else:
        print("[WARN] OverTime feature not found in feature list")

    # Plot top 15
    top15 = feat_imp.head(15)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#E74C3C" if "over_time" in f.lower() else "#2E86AB"
              for f in top15["feature"]]

    bars = ax.barh(
        top15["feature"][::-1],
        top15["importance"][::-1],
        color=colors[::-1],
        edgecolor="white",
    )
    ax.set_title(
        "Top 15 Feature Importances — Random Forest Model",
        fontsize=14, fontweight="bold",
    )
    ax.set_xlabel("Feature Importance")

    # Add value labels
    for bar, val in zip(bars, top15["importance"][::-1]):
        ax.text(
            bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=9,
        )

    # Legend for OverTime highlight
    ax.text(
        0.95, 0.05,
        "Red = OverTime feature",
        transform=ax.transAxes, fontsize=9, color="#E74C3C",
        ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray"),
    )

    plt.tight_layout()
    save_path = EDA_CHARTS_DIR / "07_feature_importance_top15.png"
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] Feature importance plot saved: {save_path.name}")

    # Save full feature importance list
    feat_imp_path = OUTPUTS_DIR / "feature_importances.csv"
    feat_imp.to_csv(feat_imp_path, index=False)
    print(f"[OK] Full feature importances saved: {feat_imp_path.name}")


def _plot_confusion_matrix(cm):
    """Plot a styled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Stayed", "Left"],
        yticklabels=["Stayed", "Left"],
        linewidths=1,
        linecolor="white",
        ax=ax,
    )
    ax.set_title("Confusion Matrix — Test Set", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    plt.tight_layout()
    save_path = EDA_CHARTS_DIR / "08_confusion_matrix.png"
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] Confusion matrix plot saved: {save_path.name}")


def run(X=None, y=None, feature_names=None, df_encoded=None):
    """
    Execute model training. If X, y are not provided, runs feature
    engineering first.
    """
    if X is None or y is None:
        from src.feature_engineering import run as run_fe
        X, y, feature_names, df_encoded = run_fe()

    model, X_train, X_test, y_train, y_test = train_model(X, y)

    print("\n[DONE] Model training complete.\n")
    return model, X, y, feature_names, df_encoded


if __name__ == "__main__":
    run()
