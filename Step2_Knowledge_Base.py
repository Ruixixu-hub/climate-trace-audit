#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

import pandas as pd
import fitz  # PyMuPDF


def to_iso_date(s: Any) -> str:
    """
    Normalize date strings into YYYY-MM-DD.
    Accepts: YYYY/M/D, YYYY-MM-DD, YYYY.MM.DD, etc.
    Returns "" if missing/unparseable.
    """
    if s is None:
        return ""
    s = str(s).strip()
    if s == "" or s.lower() == "nan":
        return ""
    s = re.sub(r"[./]", "-", s)
    try:
        dt = pd.to_datetime(s, errors="coerce")
        if pd.isna(dt):
            return ""
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return ""


def safe_int_year(x: Any) -> Optional[int]:
    if x is None:
        return None
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return None
    try:
        return int(float(s))  # handle 2023.0
    except Exception:
        return None


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def write_jsonl_line(fp, obj: Dict[str, Any]) -> None:
    fp.write(json.dumps(obj, ensure_ascii=False) + "\n")


def ocr_page_with_tesseract(page: fitz.Page, dpi: int = 200) -> str:
    """
    OCR a PyMuPDF page by rasterizing to an image and running pytesseract.
    Returns OCR text or "" on failure.

    Requirements (if you want OCR to work):
      - system binary: tesseract
      - python packages: pytesseract, pillow
    """
    try:
        import pytesseract
        from PIL import Image
        import io

        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img) or ""
        return text.replace("\x00", "").strip()
    except Exception:
        return ""


def extract_pdf_pages(
    pdf_path: Path,
    doc_meta: Dict[str, Any],
    pages_out_fp,
    errors_fp,
    threshold: int = 50,
    ocr_dpi: int = 200,
) -> Tuple[int, int, bool, int, int]:
    """
    Extract page-level text from a PDF.
    OCR policy (minimal):
      - if doc_meta["ocr_mode"] != "none": attempt OCR ONLY when pdf-extracted text is too short (< threshold)
      - if OCR produces >= threshold chars, replace "text" with OCR text

    Returns:
      (n_pages, total_chars, needs_ocr_flag, n_ocr_pages_applied, total_ocr_chars_added)
    """
    n_pages = 0
    total_chars = 0
    needs_ocr = False

    n_ocr_pages_applied = 0
    total_ocr_chars_added = 0

    ocr_mode = str(doc_meta.get("ocr_mode", "none")).strip().lower()
    if ocr_mode not in {"none", "full", "pages"}:
        ocr_mode = "none"

    try:
        doc = fitz.open(pdf_path)
        n_pages = doc.page_count

        short_pages = 0  # for needs_ocr_flag heuristic (based on PDF text only)

        for i in range(n_pages):
            page = doc.load_page(i)

            # page-level image info (per-page, not whole doc)
            images = page.get_images(full=True) or []
            image_count = len(images)

            # PDF text extraction first
            text_pdf = page.get_text("text") or ""
            text_pdf = text_pdf.replace("\x00", "").strip()
            text_len_pdf = len(text_pdf)

            if text_len_pdf < threshold:
                short_pages += 1

            text = text_pdf
            text_source = "pdf"
            ocr_applied = False
            text_ocr = ""
            text_len_ocr = 0

            # Suspected scan flag should be based on PDF extraction, not OCR output
            # is_suspected_scan = (text_len_pdf < threshold and image_count > 0)
            SCAN_TEXT_MAX = 200  
            is_suspected_scan = (text_len_pdf < SCAN_TEXT_MAX and image_count > 0)

            extractor_warning = "image_only_or_scanned" if is_suspected_scan else ""

            # OCR policy: only if enabled AND pdf text too short
            if ocr_mode != "none":
                # if text_len_pdf < threshold:
                if (text_len_pdf < threshold) or is_suspected_scan:
                    text_ocr = ocr_page_with_tesseract(page, dpi=ocr_dpi)
                    text_ocr = text_ocr.replace("\x00", "").strip()
                    text_len_ocr = len(text_ocr)

                    # only trust OCR if it actually yields meaningful text
                    if text_len_ocr >= threshold:
                        text = text_ocr
                        text_source = "ocr"
                        ocr_applied = True
                        n_ocr_pages_applied += 1
                        total_ocr_chars_added += max(0, text_len_ocr - text_len_pdf)

            text_len = len(text)
            total_chars += text_len

            page_obj = {
                "doc_id": doc_meta.get("doc_id", ""),
                "company": doc_meta.get("company", ""),
                "country": doc_meta.get("country", ""),
                "doc_type": doc_meta.get("doc_type", ""),
                "year_label": doc_meta.get("year_label", None),
                "fy_or_cy": doc_meta.get("fy_or_cy", ""),
                "period_start": doc_meta.get("period_start", ""),
                "period_end": doc_meta.get("period_end", ""),
                "source": doc_meta.get("source", ""),
                "language": doc_meta.get("language", ""),
                "file_name": doc_meta.get("file_name", ""),
                "file_path_rel": doc_meta.get("file_path_rel", ""),

                "ocr_mode": ocr_mode,

                "page_index": i + 1,          # 1-based
                "page_index_0": i,            # 0-based
                "page_uid": f"{doc_meta.get('doc_id','')}#p{i+1}",

                # main text field used by downstream retrieval
                "text": text,
                "text_len": text_len,

                # diagnostics / provenance quality fields
                "text_source": text_source,          # "pdf" or "ocr"
                "ocr_applied": ocr_applied,
                "text_len_pdf": text_len_pdf,
                "text_len_ocr": text_len_ocr,

                # scan/unreadable signals (no OCR needed)
                "image_count": image_count,
                "is_suspected_scan": is_suspected_scan,
                "extractor_warning": extractor_warning,

                "extraction_method": "pymupdf_get_text(+optional_ocr)",
            }
            write_jsonl_line(pages_out_fp, page_obj)

        doc.close()

        # needs_ocr heuristic uses PDF text only
        if n_pages > 0 and (short_pages / n_pages) >= 0.7:
            needs_ocr = True

    except Exception as e:
        errors_fp.write(f"[PDF_ERROR] {pdf_path} | {repr(e)}\n")
        needs_ocr = True  # conservative

    return n_pages, total_chars, needs_ocr, n_ocr_pages_applied, total_ocr_chars_added


def extract_excel_tables(
    xls_path: Path,
    doc_meta: Dict[str, Any],
    tables_root: Path,
    tables_manifest_fp,
    errors_fp,
) -> Tuple[int, int]:
    """
    Extract each sheet into CSV under processed/tables/{doc_id}/
    Returns: (n_sheets, n_tables_written)
    """
    n_sheets = 0
    n_written = 0

    doc_id = doc_meta.get("doc_id", "unknown_doc")
    out_dir = tables_root / doc_id
    ensure_dir(out_dir)

    try:
        xls = pd.ExcelFile(xls_path)
        sheets = xls.sheet_names
        n_sheets = len(sheets)

        for sheet in sheets:
            try:
                df = pd.read_excel(xls, sheet_name=sheet)
                safe_sheet = re.sub(r"[^\w\-]+", "_", sheet.strip())[:80] or "sheet"
                out_csv = out_dir / f"{safe_sheet}.csv"
                df.to_csv(out_csv, index=False, encoding="utf-8")

                meta = {
                    "doc_id": doc_id,
                    "company": doc_meta.get("company", ""),
                    "country": doc_meta.get("country", ""),
                    "doc_type": doc_meta.get("doc_type", ""),
                    "year_label": doc_meta.get("year_label", None),
                    "period_start": doc_meta.get("period_start", ""),
                    "period_end": doc_meta.get("period_end", ""),
                    "file_name": doc_meta.get("file_name", ""),
                    "file_path_rel": doc_meta.get("file_path_rel", ""),
                    "sheet_name": sheet,
                    "output_csv_rel": str(out_csv.relative_to(tables_root.parent)).replace("\\", "/"),
                    "n_rows": int(df.shape[0]),
                    "n_cols": int(df.shape[1]),
                }
                write_jsonl_line(tables_manifest_fp, meta)
                n_written += 1

            except Exception as e_sheet:
                errors_fp.write(f"[XLS_SHEET_ERROR] {xls_path} | sheet={sheet} | {repr(e_sheet)}\n")

    except Exception as e:
        errors_fp.write(f"[XLS_ERROR] {xls_path} | {repr(e)}\n")

    return n_sheets, n_written


def main():
    parser = argparse.ArgumentParser(
        description="Step 2: Build evidence store (pages.jsonl + tables/...) from manifest + dataset root."
    )
    parser.add_argument("--dataset_root", required=True, help="Path to the original_dataset folder")
    parser.add_argument("--manifest", required=True, help="Path to manifest_v7.csv")
    parser.add_argument("--out_dir", default="processed", help="Output folder (default: processed)")
    parser.add_argument("--skip_existing", action="store_true", help="Skip documents already in docs.jsonl")
    # optional knobs
    parser.add_argument("--threshold", type=int, default=50, help="Text length threshold to treat as 'too short' (default: 50)")
    parser.add_argument("--ocr_dpi", type=int, default=200, help="OCR rasterization DPI (default: 200)")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).expanduser()
    manifest_path = Path(args.manifest).expanduser()
    out_dir = Path(args.out_dir).expanduser()

    ensure_dir(out_dir)
    tables_root = out_dir / "tables"
    ensure_dir(tables_root)

    pages_jsonl = out_dir / "pages.jsonl"
    docs_jsonl = out_dir / "docs.jsonl"
    tables_manifest = out_dir / "tables_manifest.jsonl"
    errors_log = out_dir / "errors.log"

    df = pd.read_csv(manifest_path)

    # Normalize dates in memory (doesn't change manifest file)
    if "period_start" in df.columns:
        df["period_start"] = df["period_start"].apply(to_iso_date)
    if "period_end" in df.columns:
        df["period_end"] = df["period_end"].apply(to_iso_date)
    if "year_label" in df.columns:
        df["year_label"] = df["year_label"].apply(safe_int_year)

    done_doc_ids = set()
    if args.skip_existing and docs_jsonl.exists():
        with docs_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    did = obj.get("doc_id")
                    if did:
                        done_doc_ids.add(did)
                except Exception:
                    continue

    with pages_jsonl.open("a", encoding="utf-8") as pages_fp, \
         docs_jsonl.open("a", encoding="utf-8") as docs_fp, \
         tables_manifest.open("a", encoding="utf-8") as tables_fp, \
         errors_log.open("a", encoding="utf-8") as err_fp:

        for _, row in df.iterrows():
            doc_id = str(row.get("doc_id", "")).strip()
            if args.skip_existing and doc_id in done_doc_ids:
                continue

            file_rel = str(row.get("file_path", "")).strip()
            if file_rel == "" or file_rel.lower() == "nan":
                err_fp.write(f"[MISSING_PATH] doc_id={doc_id}\n")
                continue

            file_path = dataset_root / file_rel
            if not file_path.exists():
                err_fp.write(f"[FILE_NOT_FOUND] {file_path} (rel={file_rel}) | doc_id={doc_id}\n")
                continue

            suffix = file_path.suffix.lower()

            ocr_mode = str(row.get("ocr_mode", "none")).strip().lower()
            if ocr_mode not in {"none", "full", "pages"}:
                ocr_mode = "none"

            doc_meta = {
                "doc_id": doc_id,
                "company": str(row.get("company", "")).strip(),
                "country": str(row.get("country", "")).strip(),
                "doc_type": str(row.get("doc_type", "")).strip(),
                "year_label": row.get("year_label", None),
                "fy_or_cy": str(row.get("fy_or_cy", "")).strip(),
                "period_start": str(row.get("period_start", "")).strip(),
                "period_end": str(row.get("period_end", "")).strip(),
                "source": str(row.get("source", "")).strip(),
                "language": str(row.get("language", "")).strip(),
                "file_name": str(row.get("file_name", "")).strip(),
                "file_path_rel": file_rel.replace("\\", "/"),
                "notes": "" if pd.isna(row.get("notes", "")) else str(row.get("notes", "")).strip(),
                "pdf_text_ok_manifest": str(row.get("pdf_text_ok", "")).strip(),
                "has_page_numbers_manifest": str(row.get("has_page_numbers", "")).strip(),

                # NEW: OCR policy from manifest
                "ocr_mode": ocr_mode,
            }

            started_at = datetime.utcnow().isoformat() + "Z"
            n_pages = 0
            total_chars = 0
            needs_ocr = False
            n_ocr_pages_applied = 0
            total_ocr_chars_added = 0

            n_sheets = 0
            n_tables_written = 0

            if suffix == ".pdf":
                n_pages, total_chars, needs_ocr, n_ocr_pages_applied, total_ocr_chars_added = extract_pdf_pages(
                    pdf_path=file_path,
                    doc_meta=doc_meta,
                    pages_out_fp=pages_fp,
                    errors_fp=err_fp,
                    threshold=args.threshold,
                    ocr_dpi=args.ocr_dpi,
                )

            elif suffix in {".xlsx", ".xls"}:
                n_sheets, n_tables_written = extract_excel_tables(
                    xls_path=file_path,
                    doc_meta=doc_meta,
                    tables_root=tables_root,
                    tables_manifest_fp=tables_fp,
                    errors_fp=err_fp,
                )
            else:
                err_fp.write(f"[UNSUPPORTED] {file_path} | doc_id={doc_id}\n")
                continue

            finished_at = datetime.utcnow().isoformat() + "Z"
            doc_summary = {
                **doc_meta,
                "file_suffix": suffix,
                "n_pages": n_pages if suffix == ".pdf" else None,
                "total_chars": total_chars if suffix == ".pdf" else None,
                "needs_ocr_flag": needs_ocr if suffix == ".pdf" else None,

                # NEW: OCR stats
                "n_ocr_pages_applied": n_ocr_pages_applied if suffix == ".pdf" else None,
                "total_ocr_chars_added": total_ocr_chars_added if suffix == ".pdf" else None,

                "n_sheets": n_sheets if suffix in {".xlsx", ".xls"} else None,
                "n_tables_written": n_tables_written if suffix in {".xlsx", ".xls"} else None,
                "started_at_utc": started_at,
                "finished_at_utc": finished_at,
            }
            write_jsonl_line(docs_fp, doc_summary)

    print("Done.")
    print(f"- pages: {pages_jsonl}")
    print(f"- docs:  {docs_jsonl}")
    print(f"- tables folder: {tables_root}")
    print(f"- tables manifest: {tables_manifest}")
    print(f"- errors: {errors_log}")


if __name__ == "__main__":
    main()

# Example:
# python Step2_knowledge_Base.py --dataset_root "./original_dataset" --manifest "./Step1_manifest.csv" --out_dir "./Step2_out_KB" --threshold 50 --ocr_dpi 200
