"""
Generate Excel reports for document tags and query results.

Produces two Excel files:
    1. document_tags.xlsx — Each document with its aggregated taxonomy tags
    2. question_tags.xlsx — Each query question with top-5 results and their tags

Usage:
    python generate_excel.py
"""

import logging
from collections import defaultdict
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
# Styling helpers
# ============================================================================
HEADER_FONT = Font(name="Calibri", bold=True, size=12, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="2F5496", end_color="2F5496", fill_type="solid")
HEADER_ALIGNMENT = Alignment(horizontal="center", vertical="center", wrap_text=True)

CELL_FONT = Font(name="Calibri", size=11)
CELL_ALIGNMENT = Alignment(vertical="top", wrap_text=True)

THIN_BORDER = Border(
    left=Side(style="thin"),
    right=Side(style="thin"),
    top=Side(style="thin"),
    bottom=Side(style="thin"),
)


def style_header(ws, headers, row=1):
    """Apply header styling to a row."""
    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=col, value=header)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = HEADER_ALIGNMENT
        cell.border = THIN_BORDER


def style_cell(cell):
    """Apply standard cell styling."""
    cell.font = CELL_FONT
    cell.alignment = CELL_ALIGNMENT
    cell.border = THIN_BORDER


# ============================================================================
# Excel 1: Document Tags
# ============================================================================
def generate_document_tags_excel(store: ChromaStore, output_path: str):
    """
    Generate an Excel file with each document and its aggregated tags.

    Columns: S.No, Document ID, Filename, Total Chunks, Assigned Tags
    """
    logger.info("Generating document_tags.xlsx...")

    # Get all items from the collection
    all_data = store.collection.get(
        include=["metadatas"],
    )

    # Aggregate tags per document
    doc_info = {}
    for metadata in all_data["metadatas"]:
        doc_id = metadata.get("document_id", "unknown")
        filename = metadata.get("filename", "unknown")
        tag_names = metadata.get("tag_names", "")

        if doc_id not in doc_info:
            doc_info[doc_id] = {
                "filename": filename,
                "chunk_count": 0,
                "all_tags": set(),
            }

        doc_info[doc_id]["chunk_count"] += 1
        for tag in tag_names.split(", "):
            tag = tag.strip()
            if tag:
                doc_info[doc_id]["all_tags"].add(tag)

    # Create workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Document Tags"

    headers = ["S.No", "Document ID", "Filename", "Total Chunks", "Assigned Tags"]
    style_header(ws, headers)

    # Set column widths
    ws.column_dimensions["A"].width = 8
    ws.column_dimensions["B"].width = 15
    ws.column_dimensions["C"].width = 60
    ws.column_dimensions["D"].width = 15
    ws.column_dimensions["E"].width = 80

    # Write data sorted by document ID
    for row_idx, doc_id in enumerate(sorted(doc_info.keys()), start=2):
        info = doc_info[doc_id]
        tags_str = ", ".join(sorted(info["all_tags"]))

        cells = [
            (row_idx, 1, row_idx - 1),
            (row_idx, 2, doc_id),
            (row_idx, 3, info["filename"]),
            (row_idx, 4, info["chunk_count"]),
            (row_idx, 5, tags_str),
        ]

        for r, c, val in cells:
            cell = ws.cell(row=r, column=c, value=val)
            style_cell(cell)

    wb.save(output_path)
    logger.info(f"Saved: {output_path} ({len(doc_info)} documents)")


# ============================================================================
# Excel 2: Question Tags
# ============================================================================
QUESTIONS = [
    "What artificial intelligence techniques have been applied to biomarker discovery in Non-Small Cell Lung Carcinoma?",
    "Which machine learning models have been used to identify diagnostic biomarkers in NSCLC?",
    "How has deep learning been used to discover prognostic biomarkers in NSCLC patients?",
    "What studies describe AI-driven radiomic biomarker discovery for NSCLC using CT imaging?",
    "How has AI been used to predict treatment response biomarkers in NSCLC immunotherapy?",
    "Which genomic biomarkers in NSCLC have been identified using machine learning approaches?",
    "How has multi-omics data integration with artificial intelligence contributed to biomarker discovery in NSCLC?",
    "What role do convolutional neural networks play in histopathology-based biomarker discovery for NSCLC?",
    "How are explainable AI methods applied in validating biomarker discovery models for NSCLC?",
    "What validation strategies are reported for AI-discovered biomarkers in NSCLC (e.g., external cohort validation, cross-validation)?",
]


def generate_question_tags_excel(
    store: ChromaStore,
    embedding_manager: EmbeddingManager,
    output_path: str,
):
    """
    Generate an Excel file with each question and its retrieval results.

    Sheet 1 — Summary: S.No, Question, Top Matched Tags
    Sheet 2 — Detailed Results: Question, Rank, Document ID, Filename, Score, Tags
    """
    logger.info("Generating question_tags.xlsx...")

    wb = Workbook()

    # --- Sheet 1: Summary ---
    ws_summary = wb.active
    ws_summary.title = "Question Summary"

    summary_headers = ["S.No", "Question", "Top Matched Tags"]
    style_header(ws_summary, summary_headers)

    ws_summary.column_dimensions["A"].width = 8
    ws_summary.column_dimensions["B"].width = 80
    ws_summary.column_dimensions["C"].width = 80

    # --- Sheet 2: Detailed Results ---
    ws_detail = wb.create_sheet("Detailed Results")

    detail_headers = [
        "S.No", "Question", "Rank", "Document ID", "Filename",
        "Similarity Score", "Assigned Tags"
    ]
    style_header(ws_detail, detail_headers)

    ws_detail.column_dimensions["A"].width = 8
    ws_detail.column_dimensions["B"].width = 70
    ws_detail.column_dimensions["C"].width = 8
    ws_detail.column_dimensions["D"].width = 15
    ws_detail.column_dimensions["E"].width = 55
    ws_detail.column_dimensions["F"].width = 18
    ws_detail.column_dimensions["G"].width = 70

    detail_row = 2

    for q_num, question in enumerate(QUESTIONS, start=1):
        logger.info(f"  Querying Q{q_num}...")
        query_emb = embedding_manager.encode_single(question)
        results = store.query(query_emb.tolist(), n_results=QUERY_TOP_K)

        # Aggregate unique tags from all results
        all_tags_for_question = set()
        for r in results:
            for tag in r["assigned_tags"].split(" | "):
                # Extract just the tag name (before the parenthetical)
                tag_name = tag.split("(")[0].strip()
                if tag_name:
                    all_tags_for_question.add(tag_name)

        tags_str = ", ".join(sorted(all_tags_for_question))

        # Summary sheet
        summary_row = q_num + 1
        for c, val in [(1, q_num), (2, question), (3, tags_str)]:
            cell = ws_summary.cell(row=summary_row, column=c, value=val)
            style_cell(cell)

        # Detail sheet
        for rank, r in enumerate(results, start=1):
            vals = [
                q_num, question, rank, r["document_id"],
                r["filename"], r["similarity_score"], r["assigned_tags"],
            ]
            for c, val in enumerate(vals, start=1):
                cell = ws_detail.cell(row=detail_row, column=c, value=val)
                style_cell(cell)
            detail_row += 1

    wb.save(output_path)
    logger.info(f"Saved: {output_path} ({len(QUESTIONS)} questions)")


# ============================================================================
# Main
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("  GENERATING EXCEL REPORTS")
    print("=" * 60)

    embedding_manager = EmbeddingManager(model_name=EMBEDDING_MODEL_NAME)
    store = ChromaStore(persist_directory=CHROMA_DIR, collection_name=COLLECTION_NAME)

    generate_document_tags_excel(store, "document_tags.xlsx")
    generate_question_tags_excel(store, embedding_manager, "question_tags.xlsx")

    print("\n✅ Excel files generated:")
    print("   • document_tags.xlsx  — Documents with their taxonomy tags")
    print("   • question_tags.xlsx  — Questions with matched tags (Summary + Detail)")
    print("=" * 60)


if __name__ == "__main__":
    setup_logging()
    main()
