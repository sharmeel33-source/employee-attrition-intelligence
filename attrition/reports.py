"""CSV, Excel and PDF exports. Every report is aggregate: no employee-level rows."""
from __future__ import annotations

import io
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import config, data, fairness, labels
from .train import comparison_table


def _safe_cell(value):
    """Stop spreadsheet programs treating text from a file as a formula."""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def sanitize(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in out.columns:
        if not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].astype(object).map(_safe_cell)
    out.columns = [_safe_cell(str(c)) for c in out.columns]
    return out


def workforce_summary(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    overall = pd.DataFrame({"measure": ["Employee records"], "value": [len(frame)]})
    sections = {"Overview": overall}
    if config.TARGET in frame.columns:
        leavers = int(data.target_vector(frame).sum())
        overall.loc[1] = ["Recorded leavers", leavers]
        overall.loc[2] = ["Attrition rate", round(leavers / len(frame), 4)]
        for column in ["Department", "JobRole", "OverTime", "BusinessTravel", "JobLevel"]:
            sections[f"By {labels.inline(column)}"] = data.attrition_by(frame, column)
    return sections


def model_evaluation(bundle: dict, variant_key: str) -> dict[str, pd.DataFrame]:
    variant = bundle["variants"][variant_key]
    test = variant["models"][variant["selected"]]["test"]
    return {
        "Model comparison": comparison_table(variant),
        "Selected model": pd.DataFrame({
            "measure": ["model", "threshold", *test],
            "value": [variant["selected"], round(variant["threshold"], 4), *test.values()]}),
    }


def fairness_report(frame: pd.DataFrame, bundle: dict, variant_key: str) -> dict[str, pd.DataFrame]:
    variant = bundle["variants"][variant_key]
    table = fairness.full_audit(frame, variant, data.target_vector(frame))
    sections = {f"{name}": group.drop(columns="attribute")
                for name, group in table.groupby("attribute", sort=False)}
    y = data.target_vector(frame)
    sections["Age gap by threshold"] = fairness.mode_comparison(frame, variant, y, "Age group")
    return sections


def quality(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    result = data.validate(frame)
    findings = ([("error", e) for e in result.errors] + [("warning", w) for w in result.warnings]
                or [("info", "No validation problems found.")])
    return {
        "Findings": pd.DataFrame(findings, columns=["level", "finding"]),
        "Columns": data.quality_report(frame),
        "Outliers (IQR)": data.outlier_report(frame),
    }


def metadata(bundle: dict, variant_key: str) -> dict[str, pd.DataFrame]:
    variant = bundle["variants"][variant_key]
    info = {**bundle["metadata"], "variant": config.VARIANTS[variant_key],
            "selected_model": variant["selected"],
            "parameters": str(variant["models"][variant["selected"]]["params"]).replace("model__", ""),
            "threshold": round(variant["threshold"], 4),
            "threshold_mode": variant["mode"],
            "train_rows": variant["n_train"], "test_rows": variant["n_test"],
            "features": ", ".join(map(labels.label, variant["features"]))}
    return {"Model metadata": pd.DataFrame({"field": list(info),
                                            "value": [str(v) for v in info.values()]})}


def _readable(sections: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out = {}
    for name, table in sections.items():
        gap_columns = [c for c in table.columns if str(c).startswith("gap in ")]
        if gap_columns:  # shown in percentage points, as on the Fairness page
            table = table.assign(**{c: (100 * table[c]).round(1) for c in gap_columns})
        out[name] = labels.table(table)
    return out


def to_csv(sections: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.StringIO()
    buffer.write(f"# {config.FICTIONAL_NOTICE}\n")
    for name, table in _readable(sections).items():
        buffer.write(f"\n# {name}\n")
        sanitize(table).to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8-sig")


def to_excel(sections: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        pd.DataFrame({"notice": [config.FICTIONAL_NOTICE]}).to_excel(
            writer, sheet_name="Read me", index=False)
        for name, table in _readable(sections).items():
            sanitize(table).to_excel(writer, sheet_name=name[:31], index=False)
    return buffer.getvalue()


def _format(value) -> str:
    if isinstance(value, float):
        return "n/a" if pd.isna(value) else f"{value:,.3f}"
    return str(value)


def to_pdf(title: str, sections: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    small = styles["BodyText"].clone("cell", fontSize=7, leading=8.5)
    document = SimpleDocTemplate(buffer, pagesize=landscape(A4), title=title,
                                 leftMargin=28, rightMargin=28)
    story = [Paragraph(escape(title), styles["Title"]),
             Paragraph(escape(config.FICTIONAL_NOTICE), styles["BodyText"]),
             Paragraph("For human-supervised research and planning only. Not a basis for "
                       "decisions about any individual.", styles["BodyText"])]
    for name, table in _readable(sections).items():
        story += [Spacer(1, 10), Paragraph(escape(name), styles["Heading2"])]
        # Wide tables are split into blocks of columns, repeating the first one.
        rest = list(table.columns[1:])
        for start in range(0, max(len(rest), 1), 8):
            columns = [table.columns[0], *rest[start:start + 8]]
            rows = [[Paragraph(escape(str(c)), small) for c in columns]]
            rows += [[Paragraph(escape(_format(v)), small) for v in row]
                     for row in table[columns].itertuples(index=False)]
            first = 130 if len(columns) > 2 else 160
            other = (document.width - first) / max(len(columns) - 1, 1)
            block = Table(rows, colWidths=[first] + [other] * (len(columns) - 1), repeatRows=1)
            block.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe7fa")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story += [block, Spacer(1, 6)]
    document.build(story)
    return buffer.getvalue()
