"""
Precision & Recall Evaluation for the Semantic Taxonomy Retrieval System.

Computes evaluation metrics by defining ground-truth relevant tags for each
query and comparing them against tags in the top-K retrieved chunks.

Metrics computed:
    - Precision:   relevant tags retrieved / total unique tags retrieved
    - Recall:      relevant tags retrieved / total expected tags
    - F1 Score:    harmonic mean of precision and recall

Generates: recall_report.xlsx

Usage:
    python evaluate_recall.py
"""

import logging
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    COLLECTION_NAME,
    QUERY_TOP_K,
    setup_logging,
)
from utils.embeddings import EmbeddingManager
from utils.chroma_store import ChromaStore

logger = logging.getLogger(__name__)

# ============================================================================
# Ground-truth: Expected relevant tags per question
# These are the taxonomy tags that a correct retrieval SHOULD surface.
# ============================================================================
GROUND_TRUTH = [
    {
        "question": "What artificial intelligence techniques have been applied to biomarker discovery in Non-Small Cell Lung Carcinoma?",
        "expected_tags": [
            "Artificial Intelligence", "Biomarker Discovery",
            "Non-Small Cell Lung Carcinoma", "Machine Learning", "Deep Learning",
        ],
    },
    {
        "question": "Which machine learning models have been used to identify diagnostic biomarkers in NSCLC?",
        "expected_tags": [
            "Machine Learning", "Diagnostic Biomarkers",
            "Non-Small Cell Lung Carcinoma", "Supervised Learning",
            "Biomarker Discovery",
        ],
    },
    {
        "question": "How has deep learning been used to discover prognostic biomarkers in NSCLC patients?",
        "expected_tags": [
            "Deep Learning", "Prognostic Biomarkers",
            "Non-Small Cell Lung Carcinoma", "Neural Networks",
            "Biomarker Discovery",
        ],
    },
    {
        "question": "What studies describe AI-driven radiomic biomarker discovery for NSCLC using CT imaging?",
        "expected_tags": [
            "Radiomic Biomarkers", "Radiomics", "Computed Tomography (CT)",
            "Artificial Intelligence", "Non-Small Cell Lung Carcinoma",
        ],
    },
    {
        "question": "How has AI been used to predict treatment response biomarkers in NSCLC immunotherapy?",
        "expected_tags": [
            "Treatment Response Prediction", "Immunotherapy",
            "Predictive Biomarkers", "Artificial Intelligence",
            "Immune Checkpoint Inhibitors",
        ],
    },
    {
        "question": "Which genomic biomarkers in NSCLC have been identified using machine learning approaches?",
        "expected_tags": [
            "Genomic Alterations", "Genomic Sequencing", "Machine Learning",
            "Non-Small Cell Lung Carcinoma", "Biomarker Discovery",
        ],
    },
    {
        "question": "How has multi-omics data integration with artificial intelligence contributed to biomarker discovery in NSCLC?",
        "expected_tags": [
            "Multi-omics Integration", "Artificial Intelligence",
            "Biomarker Discovery", "Transcriptomic Signatures",
            "Molecular Profiling",
        ],
    },
    {
        "question": "What role do convolutional neural networks play in histopathology-based biomarker discovery for NSCLC?",
        "expected_tags": [
            "Convolutional Neural Networks (CNN)", "Histopathology Imaging",
            "Biomarker Discovery", "Pathomics",
            "Whole Slide Imaging (WSI)",
        ],
    },
    {
        "question": "How are explainable AI methods applied in validating biomarker discovery models for NSCLC?",
        "expected_tags": [
            "Explainable AI (XAI)", "Model Interpretability",
            "Biomarker Discovery", "Non-Small Cell Lung Carcinoma",
            "Predictive Modeling",
        ],
    },
    {
        "question": "What validation strategies are reported for AI-discovered biomarkers in NSCLC (e.g., external cohort validation, cross-validation)?",
        "expected_tags": [
            "Biomarker Discovery", "Predictive Biomarkers",
            "Prognostic Biomarkers", "Machine Learning",
            "Non-Small Cell Lung Carcinoma",
        ],
    },
]

# ============================================================================
# Styling helpers
# ============================================================================
HEADER_FONT = Font(name="Calibri", bold=True, size=12, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
HEADER_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)

CELL_FONT = Font(name="Calibri", size=11)
CELL_ALIGN = Alignment(vertical="top", wrap_text=True)



THIN_BORDER = Border(
    left=Side(style="thin"), right=Side(style="thin"),
    top=Side(style="thin"), bottom=Side(style="thin"),
)


def sc(cell, font=CELL_FONT, align=CELL_ALIGN, fill=None):
    """Apply styling to a cell."""
    cell.font = font
    cell.alignment = align
    cell.border = THIN_BORDER
    if fill:
        cell.fill = fill
    return cell


# ============================================================================
# Precision, Recall & F1 computation
# ============================================================================
def compute_metrics(
    store: ChromaStore,
    embedding_manager: EmbeddingManager,
    top_k: int = QUERY_TOP_K,
) -> list[dict]:
    """Compute precision, recall, and F1 for each ground-truth query."""

    results_data = []

    for q_idx, gt in enumerate(GROUND_TRUTH, start=1):
        question = gt["question"]
        expected = set(gt["expected_tags"])

        # Query the system
        query_emb = embedding_manager.encode_single(question)
        results = store.query(query_emb.tolist(), n_results=top_k)

        # Collect all retrieved tags from the results
        retrieved_tags = set()
        for r in results:
            tag_str = r.get("assigned_tags", "")
            for tag_entry in tag_str.split(" | "):
                tag_name = tag_entry.split("(")[0].strip()
                if tag_name:
                    retrieved_tags.add(tag_name)

        # Compute metrics
        found_tags = expected & retrieved_tags
        missed_tags = expected - retrieved_tags
        extra_tags = retrieved_tags - expected  # retrieved but not expected

        recall = len(found_tags) / len(expected) if expected else 0.0
        precision = len(found_tags) / len(retrieved_tags) if retrieved_tags else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        results_data.append({
            "q_num": q_idx,
            "question": question,
            "expected_tags": sorted(expected),
            "retrieved_tags": sorted(retrieved_tags),
            "found_tags": sorted(found_tags),
            "missed_tags": sorted(missed_tags),
            "extra_tags": sorted(extra_tags),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "top_results": results,
        })

        logger.info(
            f"Q{q_idx}: P={precision:.2%}  R={recall:.2%}  F1={f1:.2%}  "
            f"({len(found_tags)}/{len(expected)} expected found, "
            f"{len(retrieved_tags)} total retrieved)"
        )

    return results_data


# ============================================================================
# Excel report generation
# ============================================================================
def generate_report_excel(results_data: list[dict], output_path: str):
    """Generate a styled precision/recall/F1 report Excel file."""

    wb = Workbook()

    # --- Sheet 1: Metrics Summary ---
    ws = wb.active
    ws.title = "Metrics Summary"

    headers = [
        "S.No", "Question", "Expected Tags", "Retrieved Tags",
        "Found Tags", "Missed Tags", "Precision (%)", "Recall (%)", "F1 Score (%)"
    ]
    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGN
        cell.border = THIN_BORDER

    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 70
    ws.column_dimensions["C"].width = 40
    ws.column_dimensions["D"].width = 45
    ws.column_dimensions["E"].width = 35
    ws.column_dimensions["F"].width = 35
    ws.column_dimensions["G"].width = 14
    ws.column_dimensions["H"].width = 14
    ws.column_dimensions["I"].width = 14

    for row_idx, rd in enumerate(results_data, start=2):
        p_pct = rd["precision"] * 100
        r_pct = rd["recall"] * 100
        f1_pct = rd["f1"] * 100

        vals = [
            rd["q_num"],
            rd["question"],
            ", ".join(rd["expected_tags"]),
            ", ".join(rd["retrieved_tags"]),
            ", ".join(rd["found_tags"]),
            ", ".join(rd["missed_tags"]) if rd["missed_tags"] else "—",
            f"{p_pct:.1f}%",
            f"{r_pct:.1f}%",
            f"{f1_pct:.1f}%",
        ]
        for col, val in enumerate(vals, 1):
            cell = ws.cell(row=row_idx, column=col, value=val)
            sc(cell)

    # Mean metrics row
    n = len(results_data)
    mean_p = sum(r["precision"] for r in results_data) / n
    mean_r = sum(r["recall"] for r in results_data) / n
    mean_f1 = sum(r["f1"] for r in results_data) / n

    summary_row = n + 2
    bold_font = Font(name="Calibri", bold=True, size=12)
    bold_blue = Font(name="Calibri", bold=True, size=12, color="2F5496")

    sc(ws.cell(row=summary_row, column=1, value=""))
    sc(ws.cell(row=summary_row, column=2, value="MEAN"),
       font=bold_font)
    for col in range(3, 7):
        sc(ws.cell(row=summary_row, column=col, value=""))
    sc(ws.cell(row=summary_row, column=7, value=f"{mean_p * 100:.1f}%"),
       font=bold_blue)
    sc(ws.cell(row=summary_row, column=8, value=f"{mean_r * 100:.1f}%"),
       font=bold_blue)
    sc(ws.cell(row=summary_row, column=9, value=f"{mean_f1 * 100:.1f}%"),
       font=bold_blue)

    # --- Sheet 2: Detailed Tag Matching ---
    ws2 = wb.create_sheet("Tag-Level Detail")

    headers2 = [
        "S.No", "Question", "Tag", "Type", "Status"
    ]
    for col, h in enumerate(headers2, 1):
        cell = ws2.cell(row=1, column=col, value=h)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGN
        cell.border = THIN_BORDER

    ws2.column_dimensions["A"].width = 8
    ws2.column_dimensions["B"].width = 70
    ws2.column_dimensions["C"].width = 38
    ws2.column_dimensions["D"].width = 20
    ws2.column_dimensions["E"].width = 22

    detail_row = 2
    for rd in results_data:
        # Expected tags: found or missed
        for tag in rd["expected_tags"]:
            found = tag in rd["found_tags"]
            vals = [
                rd["q_num"], rd["question"], tag,
                "Expected",
                "✓ Found" if found else "✗ Missed",
            ]
            for col, val in enumerate(vals, 1):
                sc(ws2.cell(row=detail_row, column=col, value=val))
            detail_row += 1

        # Extra retrieved tags (not in expected)
        for tag in rd.get("extra_tags", []):
            vals = [
                rd["q_num"], rd["question"], tag,
                "Extra (retrieved)", "— Not expected",
            ]
            for col, val in enumerate(vals, 1):
                sc(ws2.cell(row=detail_row, column=col, value=val))
            detail_row += 1

    wb.save(output_path)
    logger.info(f"Saved: {output_path}")


# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "=" * 70)
    print("  PRECISION / RECALL / F1 EVALUATION")
    print("=" * 70)

    embedding_manager = EmbeddingManager(model_name=EMBEDDING_MODEL_NAME)
    store = ChromaStore(persist_directory=CHROMA_DIR, collection_name=COLLECTION_NAME)

    stats = store.get_collection_stats()
    print(f"\n  Collection: {stats['collection_name']}")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Queries: {len(GROUND_TRUTH)}")
    print(f"  Top-K: {QUERY_TOP_K}\n")

    # Compute metrics
    results_data = compute_metrics(store, embedding_manager)

    # Print console summary
    print("\n" + "-" * 78)
    print(f"  {'Q#':<4} {'Prec':>7} {'Recall':>7} {'F1':>7}   Question")
    print("-" * 78)
    for rd in results_data:
        p = rd["precision"] * 100
        r = rd["recall"] * 100
        f1 = rd["f1"] * 100
        marker = "✓" if f1 >= 60 else ("~" if f1 >= 40 else "✗")
        print(
            f"  Q{rd['q_num']:<3} {p:>6.1f}% {r:>6.1f}% {f1:>6.1f}%  {marker}  "
            f"{rd['question'][:48]}..."
        )
    print("-" * 78)

    n = len(results_data)
    mean_p = sum(r["precision"] for r in results_data) / n * 100
    mean_r = sum(r["recall"] for r in results_data) / n * 100
    mean_f1 = sum(r["f1"] for r in results_data) / n * 100
    print(f"\n  MEAN  Precision: {mean_p:.1f}%   Recall: {mean_r:.1f}%   F1: {mean_f1:.1f}%")
    print("=" * 70)

    # Generate Excel report
    generate_report_excel(results_data, "recall_report.xlsx")

    print("\n✅ Report saved: recall_report.xlsx")
    print("   • Sheet 1: Metrics Summary (Precision / Recall / F1 per question)")
    print("   • Sheet 2: Tag-Level Detail (expected vs. extra tags)")
    print("=" * 70)


if __name__ == "__main__":
    setup_logging()
    main()
