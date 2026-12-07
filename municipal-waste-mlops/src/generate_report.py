"""Build a PDF report from actual saved training, MLflow, and test results.

Run only after dataset generation, training, and final evaluation. The report
fails clearly when evidence files are missing instead of inventing metrics.
"""
import json
from pathlib import Path
from xml.sax.saxutils import escape

import mlflow
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"
MLFLOW_DIR = PROJECT_ROOT / "mlruns"


def _required_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required actual project results are missing: {path}")
    return pd.read_csv(path)


def _table(rows: list[list[object]], widths: list[float] | None = None) -> Table:
    formatted = [[Paragraph(escape(str(value)), getSampleStyleSheet()["BodyText"]) for value in row]
                 for row in rows]
    result = Table(formatted, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B7C9D6")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return result


def _metrics_table(frame: pd.DataFrame, columns: list[str], numeric_columns: list[str]) -> Table:
    rows: list[list[object]] = [columns]
    for record in frame[columns].to_dict(orient="records"):
        rows.append([
            f"{record[column]:.4f}" if column in numeric_columns else record[column]
            for column in columns
        ])
    return _table(rows)


def generate_report() -> Path:
    """Generate the evidence-based project PDF; never supply default metrics."""
    validation = _required_csv(REPORT_DIR / "validation_results.csv")
    comparison = _required_csv(REPORT_DIR / "final_comparison.csv")
    metadata_path = PROJECT_ROOT / "models" / "selected_model.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Selected model metadata is missing: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    for version in ("v1", "v2"):
        if not (PROJECT_ROOT / "data" / "raw" / f"waste_{version}.csv").is_file():
            raise FileNotFoundError(f"Raw {version} data is missing; generate datasets first")

    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    experiment = mlflow.get_experiment_by_name("municipal-waste-volume")
    if experiment is None:
        raise RuntimeError("The MLflow experiment has not been recorded; train models first")
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"), spaceAfter=12,
    )
    story = [
        Paragraph("Municipal Waste Collection Volume Prediction", title_style),
        Paragraph("End-to-end MLOps project report", styles["Heading2"]),
        Spacer(1, 5 * mm),
        Paragraph("1. Project introduction and objective", styles["Heading1"]),
        Paragraph(
            "This project estimates municipal collection volume in cubic metres from "
            "eight operational inputs. It demonstrates reproducible synthetic data "
            "generation, leakage-aware model selection, experiment tracking, final "
            "locked-test evaluation, workflow orchestration, API serving, and CI.",
            styles["BodyText"],
        ),
        Paragraph("2. Problem statement", styles["Heading1"]),
        Paragraph(
            "Collection volume is a continuous numerical quantity, so the task is "
            "regression. The record identifier and target are excluded from model "
            "inputs. Random noise and the simulation equation are not features.",
            styles["BodyText"],
        ),
        Paragraph("3. Dataset generation and versions", styles["Heading1"]),
        Paragraph(
            "V1 contains 800 records generated with seed 42 under the baseline input "
            "distributions. V2 contains 400 records generated with seed 43 and shifted "
            "draws for commercial units, days since collection, footfall, and recycling. "
            "Inputs are mapped to stated physical ranges; integer values are rounded "
            "and normalized again before calculating the target. Independent normal "
            "noise has standard deviation 3.",
            styles["BodyText"],
        ),
    ]

    distribution_rows: list[list[object]] = [["Version", "Records", "Target mean (m3)", "Target std (m3)"]]
    for version in ("v1", "v2"):
        data = pd.read_csv(PROJECT_ROOT / "data" / "raw" / f"waste_{version}.csv")
        target = data["collection_volume_m3"]
        distribution_rows.append([version.upper(), len(data), f"{target.mean():.4f}", f"{target.std():.4f}"])
    story.extend([
        _table(distribution_rows),
        Paragraph("4. Data versioning and splitting", styles["Heading1"]),
        Paragraph(
            "The two versions are stored as separate raw CSVs. Each version is split "
            "independently into 60% training, 20% validation, and 20% locked testing "
            "with random_state=21. Imputation and scaling are fitted only as part of "
            "pipelines trained on the training partitions. Validation selects models; "
            "test data is only read by the final evaluation stage.",
            styles["BodyText"],
        ),
        Paragraph("5. Feature engineering and preprocessing", styles["Heading1"]),
        Paragraph(
            "The shared transformation adds estimated_household_load, "
            "commercial_activity, and collection_delay_load. Three feature sets are "
            "compared: original, original plus derived, and selected derived/operational "
            "features. A scikit-learn Pipeline and ColumnTransformer apply median "
            "imputation and StandardScaler after feature generation, ensuring the same "
            "transformation is used at inference.",
            styles["BodyText"],
        ),
        Paragraph("6. Models and hyperparameter tuning", styles["Heading1"]),
        Paragraph(
            "Ridge Regression is the mandatory baseline. Random Forest, Gradient "
            "Boosting, and Extra Trees regressors are compared across both dataset "
            "versions and all feature sets. A three-fold GridSearchCV tunes a Gradient "
            "Boosting candidate using only the V1 training split. Validation RMSE is "
            "the sole selection criterion; validation MAE and R-squared are also logged.",
            styles["BodyText"],
        ),
        Paragraph("7. MLflow experiment evidence", styles["Heading1"]),
        Paragraph(
            f"Experiment: {escape(experiment.name)}. Recorded run count at report "
            f"generation: {len(runs)}. Each training run logs its dataset version, "
            "algorithm, feature combination, hyperparameters, validation metrics, and "
            "model artifact. Model registration is attempted when the configured "
            "tracking store supports it.",
            styles["BodyText"],
        ),
        Paragraph("8. Validation model comparison", styles["Heading1"]),
        _metrics_table(
            validation.head(12),
            ["dataset_version", "algorithm", "feature_combination", "validation_rmse", "validation_mae", "validation_r2"],
            ["validation_rmse", "validation_mae", "validation_r2"],
        ),
        Paragraph(
            "The selected configuration, determined by validation RMSE, is "
            f"{escape(str(metadata['selected_model']['algorithm']))} on "
            f"{escape(str(metadata['selected_model']['dataset_version']).upper())} with "
            f"the {escape(str(metadata['selected_model']['feature_combination']))} "
            "feature set. No test score is used for this choice.",
            styles["BodyText"],
        ),
        PageBreak(),
        Paragraph("9. Frozen-model locked-test evaluation", styles["Heading1"]),
        Paragraph(
            "The two saved, frozen pipelines are scored without refitting on the V1, "
            "V2, and pooled locked-test partitions. Values below are loaded directly "
            "from reports/final_comparison.csv produced by src/evaluate.py.",
            styles["BodyText"],
        ),
        _metrics_table(comparison, ["model", "test_dataset", "records", "rmse", "mae", "r2"], ["rmse", "mae", "r2"]),
        Paragraph("10. Prefect workflow architecture", styles["Heading1"]),
        Paragraph(
            "The flow executes dataset generation, validation, feature dataset creation, "
            "splitting, training with MLflow tracking, experiment verification, and "
            "frozen-model evaluation in dependency order. A task failure is logged and "
            "propagated so the flow stops rather than presenting partial completion.",
            styles["BodyText"],
        ),
        Paragraph("11. GitHub Actions CI/CD", styles["Heading1"]),
        Paragraph(
            "The workflow provisions Python, installs requirements in the GitHub runner, "
            "generates data, creates splits, trains artifacts, and runs pytest. Tests "
            "cover dataset shape/ranges, model loading and numerical predictions, and "
            "valid and invalid API requests.",
            styles["BodyText"],
        ),
        Paragraph("12. FastAPI deployment", styles["Heading1"]),
        Paragraph(
            "The API exposes GET /health and POST /predict. Pydantic validates all "
            "physical ranges, integer inputs, and the binary event flag. The endpoint "
            "loads models/final_model.joblib on demand and returns "
            "predicted_collection_volume_m3 in m3. The included Dockerfile serves the "
            "same application on port 8000.",
            styles["BodyText"],
        ),
        Paragraph("13. Conclusion", styles["Heading1"]),
        Paragraph(
            "The project keeps synthetic data generation reproducible, separates model "
            "selection from final testing, packages feature engineering and preprocessing "
            "with the estimator, and makes artifacts and evidence reproducible from the "
            "documented commands. Reported metrics are read from the actual run outputs; "
            "this generator does not insert example or fabricated scores.",
            styles["BodyText"],
        ),
    ])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORT_DIR / "project_report.pdf"
    document = SimpleDocTemplate(
        str(output_path), pagesize=A4, rightMargin=17 * mm, leftMargin=17 * mm,
        topMargin=17 * mm, bottomMargin=17 * mm,
        title="Municipal Waste Collection Volume Prediction - MLOps Report",
        author="Municipal Waste MLOps Project",
    )
    document.build(story)
    return output_path


if __name__ == "__main__":
    print(f"Generated report: {generate_report()}")
