from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
)


def load_german_credit_data() -> pd.DataFrame:
    """Load UCI Statlog German Credit Data (id=144), with local fallback if already saved."""
    local_csv = Path("data/german_credit.csv")
    if local_csv.exists():
        return pd.read_csv(local_csv)

    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=144)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        target_col = df.columns[-1]
        # UCI German Credit: 1 = Good (creditworthy), 2 = Bad (high risk)
        df["creditworthy"] = (df[target_col] == 1).astype(int)
        df = df.drop(columns=[target_col])
        local_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(local_csv, index=False)
        return df
    except Exception as exc:
        raise RuntimeError(
            "Could not fetch UCI German Credit Data (id=144). "
            "Check your internet connection or place a CSV at data/german_credit.csv."
        ) from exc


def main() -> None:
    df = load_german_credit_data()
    print("Loaded shape:", df.shape)
    print("Target distribution (1=Creditworthy, 0=High Risk):")
    print(df["creditworthy"].value_counts())

    # Feature engineering on common UCI German Credit columns when present
    if "Attribute5" in df.columns and "Attribute2" in df.columns:
        df["monthly_installment_est"] = df["Attribute5"] / df["Attribute2"].replace(0, np.nan)
    if "Attribute5" in df.columns and "Attribute13" in df.columns:
        df["amount_per_age"] = df["Attribute5"] / df["Attribute13"].replace(0, np.nan)

    X = df.drop(columns=["creditworthy"])
    y = df["creditworthy"]

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    plt.figure(figsize=(8, 6))
    fitted_pipes = {}

    for name, clf in models.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")

        pipe.fit(X_train, y_train)
        fitted_pipes[name] = pipe

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        results.append(
            {
                "Model": name,
                "CV_ROC_AUC_Mean": cv_auc.mean(),
                "Test_Precision": precision_score(y_test, y_pred, zero_division=0),
                "Test_Recall": recall_score(y_test, y_pred, zero_division=0),
                "Test_F1": f1_score(y_test, y_pred, zero_division=0),
                "Test_ROC_AUC": roc_auc_score(y_test, y_proba),
            }
        )

        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, zero_division=0))
        RocCurveDisplay.from_predictions(y_test, y_proba, name=name, ax=plt.gca())

    plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
    plt.title("ROC Curve Comparison - German Credit Scoring")
    plt.legend()
    plt.tight_layout()
    plt.savefig("roc_curve_comparison.png", dpi=150)
    plt.close()

    results_df = pd.DataFrame(results).sort_values(by="Test_ROC_AUC", ascending=False)
    print("\n=== Model Comparison Summary ===")
    print(results_df.to_string(index=False))
    results_df.to_csv("metrics_summary.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    best_preds = fitted_pipes[best_name].predict(X_test)

    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["High Risk (0)", "Creditworthy (1)"],
        yticklabels=["High Risk (0)", "Creditworthy (1)"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig("confusion_matrix_best_model.png", dpi=150)
    plt.close()

    # Top 12 feature importances from Random Forest
    rf_pipe = fitted_pipes["Random Forest"]
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["clf"].feature_importances_
    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values(by="importance", ascending=False)
        .head(12)
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(data=imp_df, x="importance", y="feature")
    plt.title("Top 12 Feature Importances - Random Forest")
    plt.tight_layout()
    plt.savefig("feature_importance_rf.png", dpi=150)
    plt.close()

    print(
        f"\nSaved metrics_summary.csv, roc_curve_comparison.png, "
        f"confusion_matrix_best_model.png, and feature_importance_rf.png (Best: {best_name})"
    )


if __name__ == "__main__":
    main()
