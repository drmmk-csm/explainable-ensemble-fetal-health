from pathlib import Path
from datetime import date
from xml.sax.saxutils import escape

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
    KeepTogether,
)


# ============================================================
# 1. PROJECT PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"

OUTPUT_FILE = REPORTS_DIR / "M1_EDA_Report.pdf"

PROJECT_TITLE = (
    "An Optimized Explainable Ensemble Learning Framework "
    "for AI-Assisted Early Fetal Health Risk Assessment "
    "Using Cardiotocography Data"
)

BATCH_ID = "AIML-A02"


# ============================================================
# 2. LOAD EXISTING EDA RESULTS
# ============================================================

required_csv_files = [
    "eda_summary.csv",
    "ctg_feature_dictionary.csv",
    "outlier_analysis.csv",
    "feature_class_analysis.csv",
    "spearman_high_correlations.csv",
]

required_plots = [
    "class_distribution.png",
    "correlation_heatmap.png",
    "LB_class_comparison.png",
    "AC_class_comparison.png",
    "ASTV_class_comparison.png",
    "ALTV_class_comparison.png",
    "MSTV_class_comparison.png",
]

for filename in required_csv_files + required_plots:
    file_path = REPORTS_DIR / filename

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required report file not found: {file_path}"
        )

eda_summary = pd.read_csv(
    REPORTS_DIR / "eda_summary.csv"
)

feature_dictionary = pd.read_csv(
    REPORTS_DIR / "ctg_feature_dictionary.csv"
)

outlier_analysis = pd.read_csv(
    REPORTS_DIR / "outlier_analysis.csv"
)

feature_class_analysis = pd.read_csv(
    REPORTS_DIR / "feature_class_analysis.csv",
    index_col=0,
)

high_correlations = pd.read_csv(
    REPORTS_DIR / "spearman_high_correlations.csv"
)

summary = dict(
    zip(eda_summary["Metric"], eda_summary["Value"])
)

total_records = int(summary["Total Records"])

class_distribution = pd.DataFrame({
    "Class": ["Normal", "Suspect", "Pathological"],
    "Label": [1, 2, 3],
    "Records": [
        int(summary["Normal Cases"]),
        int(summary["Suspect Cases"]),
        int(summary["Pathological Cases"]),
    ],
})

class_distribution["Percentage"] = (
    class_distribution["Records"] / total_records * 100
).round(2)

assert class_distribution["Records"].sum() == total_records
assert len(feature_dictionary) == int(
    summary["Total Input Features"]
)


# ============================================================
# 3. REPORT STYLING
# ============================================================

NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#245B91")
LIGHT_BLUE = colors.HexColor("#EAF1F8")
DARK_TEXT = colors.HexColor("#263238")
LIGHT_GREY = colors.HexColor("#F5F7FA")

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="CoverTitleCustom",
    fontName="Helvetica-Bold",
    fontSize=22,
    leading=29,
    textColor=NAVY,
    alignment=TA_CENTER,
    spaceAfter=20,
))

styles.add(ParagraphStyle(
    name="CoverSubtitleCustom",
    fontName="Helvetica",
    fontSize=13,
    leading=20,
    textColor=DARK_TEXT,
    alignment=TA_CENTER,
    spaceAfter=15,
))

styles.add(ParagraphStyle(
    name="SectionCustom",
    fontName="Helvetica-Bold",
    fontSize=16,
    leading=21,
    textColor=NAVY,
    spaceBefore=12,
    spaceAfter=12,
    keepWithNext=True,
))

styles.add(ParagraphStyle(
    name="BodyCustom",
    fontName="Helvetica",
    fontSize=10.5,
    leading=16,
    textColor=DARK_TEXT,
    spaceAfter=10,
))

styles.add(ParagraphStyle(
    name="CaptionCustom",
    fontName="Helvetica-Oblique",
    fontSize=9,
    leading=13,
    alignment=TA_CENTER,
    textColor=colors.grey,
    spaceBefore=6,
    spaceAfter=12,
))

styles.add(ParagraphStyle(
    name="TableCellCustom",
    fontName="Helvetica",
    fontSize=9,
    leading=12,
    textColor=DARK_TEXT,
))

styles.add(ParagraphStyle(
    name="TableHeaderCustom",
    fontName="Helvetica-Bold",
    fontSize=9,
    leading=12,
    textColor=colors.white,
))

document = SimpleDocTemplate(
    str(OUTPUT_FILE),
    pagesize=A4,
    rightMargin=42,
    leftMargin=42,
    topMargin=55,
    bottomMargin=48,
    title="M1 - Data Understanding and EDA Report",
    author=BATCH_ID,
)

story = []


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def add_heading(text):
    story.append(
        Paragraph(text, styles["SectionCustom"])
    )


def add_paragraph(text):
    story.append(
        Paragraph(text, styles["BodyCustom"])
    )


def add_table(dataframe, column_widths=None):

    def format_value(value):
        if pd.isna(value):
            return "-"
        if isinstance(value, float):
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return str(value)

    header = [
        Paragraph(
            escape(str(column)),
            styles["TableHeaderCustom"],
        )
        for column in dataframe.columns
    ]

    rows = [header]

    for row in dataframe.itertuples(index=False, name=None):
        rows.append([
            Paragraph(
                escape(format_value(value)),
                styles["TableCellCustom"],
            )
            for value in row
        ])

    table = Table(
        rows,
        colWidths=column_widths,
        repeatRows=1,
        hAlign="CENTER",
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, LIGHT_GREY]),
        ("GRID", (0, 0), (-1, -1),
         0.35, colors.HexColor("#D4DCE5")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))

    story.append(table)
    story.append(Spacer(1, 12))


def add_plot(filename, caption, max_height=340):

    image_path = REPORTS_DIR / filename

    original_width, original_height = ImageReader(
        str(image_path)
    ).getSize()

    scale = min(
        490 / original_width,
        max_height / original_height,
    )

    image = Image(
        str(image_path),
        width=original_width * scale,
        height=original_height * scale,
    )

    image.hAlign = "CENTER"

    story.append(KeepTogether([
        image,
        Paragraph(caption, styles["CaptionCustom"]),
    ]))


def page_footer(canvas, doc):

    canvas.saveState()

    page_width, page_height = A4

    canvas.setStrokeColor(NAVY)
    canvas.setLineWidth(0.8)

    canvas.line(
        42,
        page_height - 35,
        page_width - 42,
        page_height - 35,
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(NAVY)

    canvas.drawString(
        42,
        page_height - 28,
        "AIML-A02 | Major Project | M1 EDA Report",
    )

    canvas.line(42, 36, page_width - 42, 36)

    canvas.drawString(
        42,
        23,
        "Academic Research - Fetal Health Assessment",
    )

    canvas.drawRightString(
        page_width - 42,
        23,
        f"Page {doc.page}",
    )

    canvas.restoreState()


# ============================================================
# 5. COVER PAGE
# ============================================================

story.append(Spacer(1, 90))

story.append(Paragraph(
    "MAJOR PROJECT",
    styles["CoverTitleCustom"],
))

story.append(Paragraph(
    PROJECT_TITLE,
    styles["CoverSubtitleCustom"],
))

story.append(Spacer(1, 35))

story.append(Paragraph(
    "MODULE 1",
    styles["CoverTitleCustom"],
))

story.append(Paragraph(
    "Data Understanding and Exploratory Data Analysis",
    styles["CoverSubtitleCustom"],
))

story.append(Spacer(1, 30))

cover_details = pd.DataFrame({
    "Information": [
        "Batch ID",
        "Dataset",
        "Development Stage",
        "Report Date",
    ],
    "Details": [
        BATCH_ID,
        "UCI Cardiotocography Dataset",
        "Week 2 - Module 1 Deliverable",
        date.today().strftime("%d %B %Y"),
    ],
})

add_table(cover_details, [150, 330])

story.append(PageBreak())


# ============================================================
# 6. EXECUTIVE SUMMARY
# ============================================================

add_heading("1. Executive Summary")

add_paragraph(
    f"This report presents the exploratory data analysis "
    f"performed on the UCI Cardiotocography dataset, "
    f"consisting of {total_records:,} observations and "
    f"{summary['Total Input Features']} input features. "
    f"The objective is to understand dataset characteristics, "
    f"data quality, class imbalance, feature distributions "
    f"and relationships before developing the proposed "
    f"explainable ensemble learning framework."
)

add_paragraph(
    "The exploratory findings provide the foundation for "
    "preprocessing, imbalance handling, feature selection "
    "and subsequent model development. Particular attention "
    "is given to the minority pathological class."
)


# ============================================================
# 7. DATASET UNDERSTANDING
# ============================================================

add_heading("2. Dataset Understanding")

add_paragraph(
    "Cardiotocography (CTG) records fetal heart rate and "
    "uterine activity. The dataset contains numerical "
    "features derived from these recordings and fetal "
    "health class labels."
)

add_paragraph(
    "<b>Dataset source:</b> UCI Machine Learning Repository "
    "- Cardiotocography Dataset."
)

add_paragraph(
    "<b>Target variable:</b> NSP, representing Normal (1), "
    "Suspect (2) and Pathological (3) fetal health classes."
)

add_table(eda_summary, [320, 160])

add_paragraph(
    "The original FileName field identifies 352 recording "
    "groups. These identifiers support group-aware data "
    "splitting but should not be interpreted as verified "
    "unique patient identifiers."
)

story.append(PageBreak())


# ============================================================
# 8. CLASS DISTRIBUTION
# ============================================================

add_heading("3. Target Class Distribution")

add_table(
    class_distribution,
    [150, 70, 120, 140],
)

add_plot(
    "class_distribution.png",
    "Figure 1. Distribution of fetal health classes.",
)

normal_count = int(summary["Normal Cases"])
pathological_count = int(summary["Pathological Cases"])

imbalance_ratio = normal_count / pathological_count

add_paragraph(
    f"The Normal-to-Pathological class imbalance ratio is "
    f"approximately {imbalance_ratio:.2f}:1. This indicates "
    f"that overall accuracy alone may not adequately "
    f"represent minority-class classification performance."
)

add_paragraph(
    "Balanced accuracy, macro F1-score, class-wise recall "
    "and pathological-class recall will therefore be "
    "important evaluation metrics."
)

story.append(PageBreak())


# ============================================================
# 9. FEATURE DICTIONARY
# ============================================================

add_heading("4. CTG Feature Dictionary")

add_paragraph(
    "The following table describes all 21 input features "
    "used in the project. Descriptions are reproduced from "
    "the existing project feature dictionary."
)

add_table(
    feature_dictionary,
    [90, 390],
)

add_paragraph(
    "<b>Measurement note:</b> Rate-based feature units "
    "and numerical scaling must be cross-checked against "
    "the original dataset documentation before clinical "
    "interpretation."
)

story.append(PageBreak())


# ============================================================
# 10. DATA QUALITY ANALYSIS
# ============================================================

add_heading("5. Data Quality Analysis")

add_paragraph(
    f"<b>Missing values:</b> The EDA summary reports "
    f"{summary['Missing Values']} missing values."
)

add_paragraph(
    "<b>Duplicate observations:</b> Duplicate records "
    "and repeated feature patterns were investigated "
    "during earlier development. No automatic duplicate "
    "removal was performed."
)

add_paragraph(
    "<b>Data leakage prevention:</b> Recording groups "
    "were recovered from the original dataset to support "
    "group-aware splitting. Preprocessing transformations "
    "and resampling must be fitted only on training data "
    "within each experimental fold."
)


# ============================================================
# 11. OUTLIER ANALYSIS
# ============================================================

add_heading("6. Outlier Analysis")

add_paragraph(
    "The interquartile range (IQR) method was used to "
    "identify observations outside the conventional "
    "lower and upper boundaries."
)

add_paragraph(
    "IQR = Q3 - Q1<br/>"
    "Lower boundary = Q1 - 1.5 x IQR<br/>"
    "Upper boundary = Q3 + 1.5 x IQR"
)

add_table(
    outlier_analysis,
    [65, 95, 95, 105, 120],
)

top_outliers = outlier_analysis.sort_values(
    "Outlier Percentage",
    ascending=False,
).head(5)

add_paragraph(
    "<b>Features with the highest flagged percentages:</b>"
)

for _, row in top_outliers.iterrows():

    add_paragraph(
        f"{escape(str(row['Feature']))}: "
        f"{int(row['Outlier Count'])} observations "
        f"({row['Outlier Percentage']:.2f}%)."
    )

add_paragraph(
    "IQR-flagged observations are not necessarily invalid "
    "measurements. Automatic removal could eliminate "
    "clinically relevant minority-class patterns. "
    "Features with zero IQR also require careful "
    "interpretation."
)

add_paragraph(
    "The current research approach retains these "
    "observations and will investigate robust preprocessing "
    "strategies during Module 2."
)

story.append(PageBreak())


# ============================================================
# 12. CLASS-WISE FEATURE ANALYSIS
# ============================================================

add_heading("7. Class-wise Feature Analysis")

add_paragraph(
    "Selected CTG features were compared across the "
    "three fetal health classes using their recorded "
    "mean values."
)

class_means = feature_class_analysis.round(4).reset_index()
class_means.rename(
    columns={class_means.columns[0]: "Class"},
    inplace=True,
)

add_table(
    class_means,
    [100, 76, 76, 76, 76, 76],
)

add_paragraph(
    "ASTV, ALTV and AC demonstrate differences across "
    "the three classes. These exploratory associations "
    "motivate further investigation through feature "
    "selection and explainability experiments."
)

add_paragraph(
    "Class-wise differences alone do not establish "
    "causality, statistical significance or definitive "
    "model-based feature importance."
)

story.append(PageBreak())

feature_plots = [
    ("LB_class_comparison.png",
     "Figure 2. Baseline fetal heart rate by class."),
    ("AC_class_comparison.png",
     "Figure 3. Acceleration feature by class."),
    ("ASTV_class_comparison.png",
     "Figure 4. Abnormal short-term variability by class."),
    ("ALTV_class_comparison.png",
     "Figure 5. Abnormal long-term variability by class."),
    ("MSTV_class_comparison.png",
     "Figure 6. Mean short-term variability by class."),
]

for index, (filename, caption) in enumerate(feature_plots):

    if index % 2 == 0:
        add_heading("7.1 Class-wise Feature Visualizations")

    add_plot(filename, caption, max_height=275)

    if index % 2 == 1:
        story.append(PageBreak())

story.append(PageBreak())


# ============================================================
# 13. CORRELATION ANALYSIS
# ============================================================

add_heading("8. Feature Correlation Analysis")

add_paragraph(
    "Pearson and Spearman correlation analyses were "
    "performed during exploratory data analysis. "
    "Pearson correlation measures linear association, "
    "whereas Spearman correlation measures monotonic "
    "association using ranks."
)

add_plot(
    "correlation_heatmap.png",
    "Figure 7. Feature correlation heatmap generated "
    "during exploratory data analysis.",
    max_height=470,
)

story.append(PageBreak())

add_heading("8.1 Highly Correlated Feature Pairs")

add_table(
    high_correlations.round(4),
    [100, 100, 140, 140],
)

add_paragraph(
    "Strong correlations among Mode, Mean and Median "
    "indicate potential redundancy among fetal heart "
    "rate histogram statistics."
)

add_paragraph(
    "The negative correlation between Width and Min "
    "also indicates a strong monotonic relationship."
)

add_paragraph(
    "Correlated features will not be removed solely "
    "based on correlation coefficients. Their predictive "
    "contribution will be evaluated through controlled "
    "feature selection experiments."
)


# ============================================================
# 14. IMPLICATIONS FOR MODULE 2
# ============================================================

add_heading("9. Implications for Preprocessing")

recommendations = [
    (
        "Duplicate handling",
        "Investigate repeated observations and establish "
        "a justified de-duplication strategy."
    ),
    (
        "Feature scaling",
        "Compare StandardScaler and RobustScaler where "
        "appropriate for the selected learning algorithms."
    ),
    (
        "Data splitting",
        "Preserve recording-group separation and class "
        "representation during experimental splitting."
    ),
    (
        "Imbalance handling",
        "Evaluate SMOTE, Borderline-SMOTE, ADASYN, "
        "SMOTE-Tomek and class-weighted learning."
    ),
    (
        "Feature selection",
        "Investigate Mutual Information, Recursive "
        "Feature Elimination and SHAP-based selection."
    ),
    (
        "Leakage prevention",
        "Fit preprocessing, feature selection and "
        "resampling within training folds only."
    ),
]

add_table(
    pd.DataFrame(
        recommendations,
        columns=["Research Task", "Planned Approach"],
    ),
    [135, 345],
)

story.append(PageBreak())


# ============================================================
# 15. LIMITATIONS AND CONCLUSION
# ============================================================

add_heading("10. Limitations")

add_paragraph(
    "This EDA describes the available dataset and does "
    "not establish clinical diagnostic validity."
)

add_paragraph(
    "The exploratory statistics summarize the complete "
    "dataset. Subsequent model selection and preprocessing "
    "decisions must be evaluated using training and "
    "validation data."
)

add_paragraph(
    "The existing test partition was previously evaluated "
    "during baseline development and cannot be described "
    "as a completely untouched independent test set."
)

add_paragraph(
    "Feature measurement units, duplicate-handling "
    "decisions and visual consistency require final "
    "verification before report submission."
)

add_heading("11. Conclusion")

add_paragraph(
    "The exploratory analysis establishes the dataset "
    "structure, class imbalance, data quality, feature "
    "characteristics, outlier patterns and correlation "
    "relationships."
)

add_paragraph(
    "These findings provide a systematic foundation "
    "for Module 2 - Preprocessing and Imbalance Handling "
    "and the subsequent development of the proposed "
    "explainable ensemble learning framework."
)


# ============================================================
# 16. REFERENCES AND REPRODUCIBILITY
# ============================================================

add_heading("12. References and Reproducibility")

add_paragraph(
    "1. UCI Machine Learning Repository. "
    "Cardiotocography Dataset. "
    "DOI: 10.24432/C51S4N."
)

add_paragraph(
    "2. Project notebook: "
    "02_data_understanding_eda.ipynb."
)

add_paragraph(
    "3. Project documentation: "
    "week1_experiment_documentation.md."
)

add_paragraph(
    "4. Existing EDA CSV reports and visualizations "
    "stored in the ctg/reports directory."
)

add_paragraph(
    "Report generation script: "
    "ctg/scripts/generate_m1_eda_report.py."
)

add_paragraph(
    "This report is generated programmatically from "
    "existing exploratory analysis outputs to support "
    "reproducibility and consistent documentation."
)


# ============================================================
# 17. GENERATE FINAL PDF
# ============================================================

document.build(
    story,
    onFirstPage=page_footer,
    onLaterPages=page_footer,
)

print("=" * 65)
print("M1 EDA REPORT GENERATED SUCCESSFULLY")
print("=" * 65)

print(f"Project root       : {PROJECT_ROOT}")
print(f"Dataset records    : {total_records}")
print(f"Input features     : {len(feature_dictionary)}")
print(f"CSV reports used   : {len(required_csv_files)}")
print(f"Plots included     : {len(required_plots)}")
print(f"Output file        : {OUTPUT_FILE}")
print(f"PDF size           : {OUTPUT_FILE.stat().st_size / 1024:.2f} KB")

print("=" * 65)