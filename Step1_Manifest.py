import re
import csv
import sys
from pathlib import Path
from datetime import date
from typing import Optional, Tuple, List
import fitz  # PyMuPDF
import hashlib


# ---------- 1) Country mapping ----------
COUNTRY_MAP = {
    "australia": "AU",
    "hong_kong": "HK",
    "singapore": "SG",
}

def normalize_country(folder_name: str) -> Optional[str]:
    key = folder_name.strip().lower().replace("-", "_").replace(" ", "_")
    key2 = key.replace("__", "_")
    # handle Hong_Kong variants
    if key2 in COUNTRY_MAP:
        return COUNTRY_MAP[key2]
    # also try removing underscores
    key3 = key2.replace("_", " ")
    if key3 in COUNTRY_MAP:
        return COUNTRY_MAP[key3]
    return None


# ---------- 2) Company canonicalization (optional but helpful) ----------
COMPANY_ALIAS = {
    "sembcorp": "Sembcorp",
    "keppel": "Keppel",
    "clp": "CLP",
    # "clp holdings": "CLP",
    "hkei": "HKEI",
    # "hk electric": "HKEI",
    # "hk electric investments": "HKEI",
    "ytlps": "YTLPS",
    # "ytl powerseraya": "YTLPS",
    "origin": "Origin",
    # "origin energy": "Origin",
    "agl": "AGL",
    # "agl energy": "AGL",
}

def canonical_company(company_folder: str) -> str:
    raw = company_folder.strip()
    low = raw.lower()
    return COMPANY_ALIAS.get(low, raw) 


# ---------- 3) Doc type guessing ----------
def guess_doc_type(file_name: str, suffix: str) -> str:
    n = file_name.lower()

    if any(k in n for k in ["assurance_statement", "assurance_report", "independent assurance", "assurance"]):
        return "assurance"

    if any(k in n for k in ["verification_statement", "verification_report", "verification"]):
        return "verification"

    index_keywords = [
        "content_index",
        "disclosure_index",
        "gri_index",
        "sasb_index",
        "hkex", "ifrs", "issb", "hkfrs", "aasb", "index"
    ]
    if any(k in n for k in index_keywords):
        return "index"

    if suffix in {".xls", ".xlsx"}:
        return "databook"

    if "tcfd" in n:
        return "tcfd"

    if "_s" in n:
        return "sustainability"
    if "_a" in n:
        return "annual"

    if any(k in n for k in ["data", "databook", "metrics"]):
        return "databook"

    return "unknown"

def _slugify(s: str, max_len: int = 32) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\.[a-z0-9]+$", "", s)  # drop extension if any
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if len(s) > max_len:
        s = s[:max_len].rstrip("_")
    return s or "file"

def _short_hash(s: str, n: int = 6) -> str:
    h = hashlib.md5((s or "").encode("utf-8")).hexdigest()
    return h[:n]

# ---------- 4) Year extraction ----------
YEAR_PATTERNS = [
    re.compile(r"_(20\d{2})"),      # _2024
    re.compile(r"\b(20\d{2})\b"),   # standalone 2024
    re.compile(r"fy\s*(20\d{2})", re.IGNORECASE),  # FY2024
]

def extract_years(file_name: str) -> List[int]:
    years = []
    for pat in YEAR_PATTERNS:
        years.extend([int(y) for y in pat.findall(file_name)])
    # keep reasonable range
    years = [y for y in years if 2000 <= y <= 2099]
    # unique but preserve order
    seen = set()
    uniq = []
    for y in years:
        if y not in seen:
            uniq.append(y)
            seen.add(y)
    return uniq

def extract_index_tag(filename_stem: str) -> str:
    """
    Extract a clean, human-readable index tag from filename stem.
    Returns e.g. 'ifrs_s2', 'hkfrs_s2', 'issb_climate', 'sasb', 'hkfrs_s2_sasb'.
    If nothing matches, returns ''.
    """
    s = (filename_stem or "").lower()

    tags = []

    # order matters: more specific first
    if re.search(r"issb", s) and re.search(r"climate", s):
        tags.append("issb_climate")

    # hkfrs/aasb/sgx etc can appear; we focus on hkfrs_s2 specifically for HK
    if re.search(r"hkfrs", s) and re.search(r"s2", s):
        tags.append("hkfrs_s2")
    elif re.search(r"ifrs", s) and re.search(r"s2", s):
        tags.append("ifrs_s2")

    if re.search(r"sasb", s):
        tags.append("sasb")

    # dedup while preserving order
    seen = set()
    out = []
    for t in tags:
        if t not in seen:
            out.append(t)
            seen.add(t)

    return "_".join(out)

# ---------- 5) Period rules ----------
CALENDAR_YEAR_COMPANIES = {"Keppel", "Sembcorp", "CLP", "HKEI"}      # Jan1-Dec31
JULY_FY_COMPANIES = {"YTLPS", "Origin", "AGL"}                      # Jul1-Jun30

def build_period(company: str, year_label: Optional[int]) -> Tuple[str, str, str]:
    """
    returns (period_start, period_end, fy_or_cy)
    format: YYYY-MM-DD
    """
    fy_or_cy = "FY" 

    if year_label is None:
        return ("", "", fy_or_cy)

    if company in CALENDAR_YEAR_COMPANIES:
        start = date(year_label, 1, 1)
        end = date(year_label, 12, 31)
        return (start.isoformat(), end.isoformat(), fy_or_cy)

    if company in JULY_FY_COMPANIES:
        # e.g. _2023 => 2022-07-01 to 2023-06-30
        start = date(year_label - 1, 7, 1)
        end = date(year_label, 6, 30)
        return (start.isoformat(), end.isoformat(), fy_or_cy)

    # unknown company rule: leave blank periods but still FY
    return ("", "", fy_or_cy)


# ---------- 6) Main build ----------
def check_pdf_text_ok(pdf_path: Path, min_alnum: int = 200) -> str:
    try:
        doc = fitz.open(pdf_path)
        n_pages = doc.page_count
        if n_pages == 0:
            doc.close()
            return "N"

        candidates = set()
        for i in range(min(3, n_pages)):
            candidates.add(i)
        mid = n_pages // 2
        for i in range(max(0, mid - 1), min(n_pages, mid + 2)):
            candidates.add(i)
        for i in range(max(0, n_pages - 3), n_pages):
            candidates.add(i)

        total = 0
        for i in sorted(candidates):
            text = doc.load_page(i).get_text("text") or ""
            total += sum(ch.isalnum() for ch in text)
            if total >= min_alnum:
                doc.close()
                return "Y"

        doc.close()
        return "N"
    except Exception:
        return "N"

def build_manifest(root: Path, out_csv: Path) -> None:
    rows = []
    used_doc_ids = set()
    allowed_suffix = {".pdf", ".xls", ".xlsx"}

    for country_dir in root.iterdir():
        if not country_dir.is_dir():
            continue

        country_code = normalize_country(country_dir.name)
        if country_code is None:
            # skip folders that aren't AU/HK/SG
            continue

        for company_dir in country_dir.iterdir():
            if not company_dir.is_dir():
                continue

            company = canonical_company(company_dir.name)

            # walk all files under company dir
            for p in company_dir.rglob("*"):
                if not p.is_file():
                    continue
                suffix = p.suffix.lower()
                if suffix not in allowed_suffix:
                    continue

                file_name = p.name
                doc_type = guess_doc_type(file_name, suffix)

                # ---------- OCR mode rules ----------
                ocr_mode = "none"  # default: no OCR for most files

                # Only force OCR for HKEI 2022 verification statement PDF
                # (use lower-case for robust matching)
                n = file_name.lower()
                if (company == "HKEI"
                        and suffix == ".pdf"
                        and "verification_statement" in n
                        and "2022" in n):
                    ocr_mode = "full"

                years = extract_years(file_name)
                year_label = max(years) if years else None

                period_start, period_end, fy_or_cy = build_period(company, year_label)

                notes_parts = []
                if len(years) >= 2:
                    notes_parts.append(f"multi-year filename: {years} -> year_label={year_label}")
                if doc_type == "unknown":
                    notes_parts.append("doctype_unknown")
                notes = " | ".join(notes_parts)

                # doc_id = ""
                if year_label is not None:
                    base_id = f"{country_code}_{company}_{year_label}_{doc_type}"

                    if doc_type == "index":
                        # Index doc_id rule:
                        #   {country_code}_{company}_{year}_{<tag(s)>}_index
                        # where tag(s) are extracted from filename stem (e.g., issb_climate / ifrs_s2 / hkfrs_s2 / sasb ...)
                        stem = p.stem
                        index_tag = extract_index_tag(stem)
                        doc_id = f"{country_code}_{company}_{year_label}" + (f"_{index_tag}" if index_tag else "") + "_index"
                    else:
                        # For annual/sustainability/assurance/verification/databook/etc:
                        # use the simple base_id without extra slug/hash encoding
                        doc_id = base_id

                    # If there is still a collision (e.g., multiple same-type files in the same year),
                    # add a minimal numeric suffix to keep doc_id unique.
                    if doc_id in used_doc_ids:
                        k = 2
                        while f"{doc_id}_{k}" in used_doc_ids:
                            k += 1
                        doc_id = f"{doc_id}_{k}"

                    used_doc_ids.add(doc_id)

                # For Step 1, we keep pdf_text_ok blank (to be filled after Step 2/3)
                pdf_text_ok = check_pdf_text_ok(p) if suffix == ".pdf" else "NA"

                rows.append({
                    "company": company,
                    "country": country_code,
                    "doc_type": doc_type,
                    "period_start": period_start,
                    "period_end": period_end,
                    "year_label": str(year_label) if year_label else "",
                    "fy_or_cy": fy_or_cy,
                    "source": "official site",
                    "file_name": file_name,
                    # "file_path": str(p),
                    "file_path": p.relative_to(root).as_posix(),
                    "pdf_text_ok": pdf_text_ok,
                    "ocr_mode": ocr_mode,
                    "has_page_numbers": "Y" if suffix == ".pdf" else "NA",
                    "language": "English",
                    "notes": notes,
                    "doc_id": doc_id,
                })

    if not rows:
        raise RuntimeError("No files found. Check root path and folder names (Australia/Hong_Kong/Singapore).")

    def safe_int(x):
        try:
            return int(x)
        except:
            return 9999

    rows.sort(key=lambda r: (
        r["country"],
        r["company"],
        safe_int(r["year_label"]),
        r["doc_type"],
        r["file_name"]
    ))

    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # basic summary
    print(f"Saved: {out_csv} | rows={len(rows)}")
    by_country = {}
    by_doctype = {}
    for r in rows:
        by_country[r["country"]] = by_country.get(r["country"], 0) + 1
        by_doctype[r["doc_type"]] = by_doctype.get(r["doc_type"], 0) + 1
    print("Count by country:", by_country)
    print("Count by doc_type:", by_doctype)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python build_manifest.py <root_dataset_folder> [output_csv]")
        sys.exit(1)

    # root_folder = Path(sys.argv[1]).expanduser().resolve()
    root_folder = Path(sys.argv[1]).expanduser()
    # out_csv = Path(sys.argv[2]).expanduser().resolve() if len(sys.argv) >= 3 else Path("manifest.csv").resolve()
    out_csv = Path(sys.argv[2]).expanduser() if len(sys.argv) >= 3 else Path("manifest.csv")

    build_manifest(root_folder, out_csv)
    
    # python Step1_Manifest.py "original_dataset" "Step1_Manifest.csv"
