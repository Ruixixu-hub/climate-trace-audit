# v6.6 note: query augmentation is enabled (M* and S14/S15 add extra_terms in run_agent_for_item).
#   * Two-book others: SR priority; annual only for S14/S15; tcfd as supplemental; index not used by default
#   * G9: prefer independent assurance/verification docs; if none:
#       - Sembcorp/Keppel: use targeted SR pages (buffer=±1) only
#       - other two-book firms: treat as undisclosed (no SR fallback)
#   * M1-M3: prefer verification if exists, else assurance; if none:
#       - Keppel: targeted SR verification pages (buffer=±1) only
#       - Sembcorp: targeted SR assurance pages (buffer=±1) only
#       - other firms: no SR fallback
# - Targeted pages injection (PDF reader page indices == Step2 page_index):
#   Sembcorp assurance statement: 2024 P18-19; 2023 P17-18; 2022 P15-16
#   Keppel assurance statement:   2024 P86-88; 2023 P94-96; 2022 P102-104
#   Keppel verification statement:2024 P89-90; 2023 P97-98; 2022 P105-106
# - Targeted injection filtering uses ONLY: "assurance statement" / "verification statement"


import argparse
import csv
import hashlib
import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None  # type: ignore

# ===========================
# 0) Ollama LLM wrapper (+ cache + audit log)
# ===========================

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "180"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0"))
OLLAMA_TOP_P = float(os.getenv("OLLAMA_TOP_P", "1"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "512"))
OLLAMA_REPEAT_PENALTY = float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.1"))

LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))
LLM_MAX_REPAIRS = int(os.getenv("LLM_MAX_REPAIRS", "3"))

AUDIT_FULL = os.getenv("LLM_AUDIT_FULL", "1").strip().lower() not in {"0", "false", "no"}

CACHE_DIR = os.getenv("LLM_CACHE_DIR", "ollama_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

_AUDIT_PATH: Optional[str] = None


def _set_audit_path(path: str) -> None:
    global _AUDIT_PATH
    _AUDIT_PATH = path


def _audit_write(obj: Dict[str, Any]) -> None:
    if not _AUDIT_PATH:
        return
    try:
        with open(_AUDIT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _hash_key(system: str, user: str, params: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(system.encode("utf-8"))
    h.update(b"\x1f")
    h.update(user.encode("utf-8"))
    h.update(b"\x1f")
    h.update(OLLAMA_MODEL.encode("utf-8"))
    h.update(b"\x1f")
    h.update(json.dumps(params, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _extract_json_object(text: str) -> Optional[str]:
    t = (text or "").strip()
    if not t:
        return None
    try:
        json.loads(t)
        return t
    except Exception:
        pass

    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cand = m.group(1).strip()
        try:
            json.loads(cand)
            return cand
        except Exception:
            pass

    i = t.find("{")
    j = t.rfind("}")
    if i != -1 and j != -1 and j > i:
        cand = t[i : j + 1].strip()
        try:
            json.loads(cand)
            return cand
        except Exception:
            pass

    return None


def _ollama_generate(system: str, prompt: str, params: Dict[str, Any]) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "system": (system or "").strip() + "\n\nReturn ONLY a valid JSON object. No extra text.",
        "prompt": prompt or "",
        "stream": False,
        "format": "json",
        "options": {
            "temperature": params["temperature"],
            "top_p": params["top_p"],
            "num_ctx": params["num_ctx"],
            "num_predict": params["num_predict"],
            "repeat_penalty": params["repeat_penalty"],
        },
    }
    r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=OLLAMA_TIMEOUT)
    r.raise_for_status()
    return (r.json() or {}).get("response", "") or ""


def call_llm(system: str, user: str, meta: Optional[Dict[str, Any]] = None) -> str:
    system = system or ""
    user = user or ""
    meta = meta or {}

    params = {
        "temperature": OLLAMA_TEMPERATURE,
        "top_p": OLLAMA_TOP_P,
        "num_ctx": OLLAMA_NUM_CTX,
        "num_predict": OLLAMA_NUM_PREDICT,
        "repeat_penalty": OLLAMA_REPEAT_PENALTY,
    }

    cache_key = _hash_key(system, user, params)
    cache_path = os.path.join(CACHE_DIR, cache_key + ".json")

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = f.read()
            salvaged = _extract_json_object(cached)
            if salvaged:
                _audit_write(
                    {
                        "ts": time.time(),
                        "event": "cache_hit",
                        "cache_key": cache_key,
                        "model": OLLAMA_MODEL,
                        "params": params,
                        "system_full": system,
                        "user_full": user,
                        "cached_response_full": salvaged,
                        "meta": meta,
                    }
                )
                return salvaged
        except Exception:
            pass

    attempt_id = str(uuid.uuid4())
    _audit_write(
        {
            "ts": time.time(),
            "event": "request",
            "attempt_id": attempt_id,
            "model": OLLAMA_MODEL,
            "params": params,
            "system_full": system,
            "user_full": user,
            "system_preview": system[:400],
            "user_preview": user[:600],
            "meta": meta,
        }
    )

    last_err = ""
    raw = ""

    for retry in range(LLM_MAX_RETRIES + 1):
        try:
            raw = _ollama_generate(system, user, params)
            salvaged = _extract_json_object(raw)
            if salvaged:
                with open(cache_path, "w", encoding="utf-8") as f:
                    f.write(salvaged)
                _audit_write(
                    {
                        "ts": time.time(),
                        "event": "response",
                        "attempt_id": attempt_id,
                        "retry": retry,
                        "repaired": False,
                        "raw_full": raw,
                        "raw_preview": raw[:800],
                        "parsed_json": salvaged,
                        "meta": meta,
                    }
                )
                return salvaged

            repaired = raw
            for rep in range(LLM_MAX_REPAIRS):
                repair_system = system + "\n\nYou must output ONLY valid JSON. Do not add explanations."
                repair_user = (
                    "Fix the following output to be a single valid JSON object with the SAME keys.\n\n"
                    f"BAD_OUTPUT_START\n{repaired}\nBAD_OUTPUT_END"
                )
                repaired = _ollama_generate(repair_system, repair_user, params)
                salv = _extract_json_object(repaired)
                if salv:
                    with open(cache_path, "w", encoding="utf-8") as f:
                        f.write(salv)
                    _audit_write(
                        {
                            "ts": time.time(),
                            "event": "response",
                            "attempt_id": attempt_id,
                            "retry": retry,
                            "repaired": True,
                            "repair_round": rep + 1,
                            "raw_full": repaired,
                            "raw_preview": repaired[:800],
                            "parsed_json": salv,
                            "meta": meta,
                        }
                    )
                    return salv

            last_err = "LLM output could not be parsed as JSON after repair attempts."
        except Exception as e:
            last_err = str(e)[:800]

        _audit_write(
            {
                "ts": time.time(),
                "event": "error",
                "attempt_id": attempt_id,
                "retry": retry,
                "error": last_err,
                "raw_full": raw,
                "raw_preview": raw[:800],
                "meta": meta,
            }
        )

        if retry < LLM_MAX_RETRIES:
            time.sleep(0.5)

    raise RuntimeError(
        f"call_llm failed after retries={LLM_MAX_RETRIES}, repairs={LLM_MAX_REPAIRS}. last_error={last_err}"
    )


# ===========================
# 1) Load utilities
# ===========================

def load_jsonl(path: str) -> List[dict]:
    out: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:  # IMPORTANT: line-by-line; do NOT use splitlines()
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def norm(s: str) -> str:
    s = (s or "").replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def safe_int_year(y: Any) -> Optional[int]:
    try:
        return int(float(y))
    except Exception:
        return None


def _lower(s: Any) -> str:
    return str(s or "").strip().lower()


# ===========================
# 2) Knowledge base (pages + tables)
# ===========================

@dataclass
class PageRec:
    doc_id: str
    file_name: str
    country: str
    company: str
    doc_type: str
    year_label: Optional[int]
    page_index: int  # 1-based
    page_uid: str
    text: str
    text_source: str
    is_suspected_scan: bool
    extractor_warning: str


@dataclass
class TableRec:
    doc_id: str
    file_name: str
    country: str
    company: str
    doc_type: str
    year_label: Optional[int]
    output_csv_path: str
    output_csv_rel: str
    sheet_name: str


class KB:
    def __init__(self, processed_dir: str):
        self.processed_dir = processed_dir
        self.pages: List[PageRec] = []
        self.tables: List[TableRec] = []
        self._table_blob_cache: Dict[str, str] = {}
        self._doc_page_count: Dict[str, int] = {}

    def load(self) -> None:
        pages_path = os.path.join(self.processed_dir, "pages.jsonl")
        if not os.path.exists(pages_path):
            raise FileNotFoundError(pages_path)

        with open(pages_path, "r", encoding="utf-8") as f:
            for line in f:  # IMPORTANT: line-by-line; do NOT use splitlines()
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "text" not in obj or "doc_id" not in obj:
                    continue

                if obj.get("page_index") is not None:
                    page_index = int(obj["page_index"])
                elif obj.get("page_index_0") is not None:
                    page_index = int(obj["page_index_0"]) + 1
                else:
                    continue

                doc_id = str(obj.get("doc_id", ""))
                self._doc_page_count[doc_id] = self._doc_page_count.get(doc_id, 0) + 1

                page_uid = str(obj.get("page_uid") or f"{doc_id}#p{page_index}")
                self.pages.append(
                    PageRec(
                        doc_id=doc_id,
                        file_name=str(obj.get("file_name", "")),
                        country=str(obj.get("country", "")),
                        company=str(obj.get("company", "")),
                        doc_type=str(obj.get("doc_type", "unknown")),
                        year_label=safe_int_year(obj.get("year_label")),
                        page_index=page_index,
                        page_uid=page_uid,
                        text=norm(obj.get("text", "")),
                        text_source=str(obj.get("text_source") or "pdf"),
                        is_suspected_scan=bool(obj.get("is_suspected_scan")) is True,
                        extractor_warning=str(obj.get("extractor_warning") or "").strip(),
                    )
                )

        tm_path = os.path.join(self.processed_dir, "tables_manifest.jsonl")
        if os.path.exists(tm_path):
            with open(tm_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    t = json.loads(line)
                    rel = t.get("output_csv_rel")
                    if not rel:
                        continue
                    csv_path = os.path.join(self.processed_dir, rel)
                    if not os.path.exists(csv_path):
                        continue
                    self.tables.append(
                        TableRec(
                            doc_id=str(t.get("doc_id", "")),
                            file_name=str(t.get("file_name", "")),
                            country=str(t.get("country", "")),
                            company=str(t.get("company", "")),
                            doc_type=str(t.get("doc_type", "unknown")),
                            year_label=safe_int_year(t.get("year_label")),
                            output_csv_path=csv_path,
                            output_csv_rel=str(rel),
                            sheet_name=str(t.get("sheet_name", "")),
                        )
                    )

    def _year_score(self, year_val: Optional[int], year_label: Optional[int]) -> int:
        if year_val is None or year_label is None:
            return 0
        return 2 if year_label == year_val else -999

    def get_page_meta(self, doc_id: str, page_index: int) -> Dict[str, Any]:
        for p in self.pages:
            if p.doc_id == doc_id and p.page_index == page_index:
                return {
                    "page_uid": p.page_uid,
                    "text_source": p.text_source,
                    "is_suspected_scan": p.is_suspected_scan,
                    "extractor_warning": p.extractor_warning,
                }
        return {}

    def get_page(self, doc_id: str, page_index: int) -> str:
        for p in self.pages:
            if p.doc_id == doc_id and p.page_index == page_index:
                return p.text
        return ""

    def find_doc_ids(self, country: str, company: str, year_val: Optional[int], doc_type: str) -> List[str]:
        # return unique doc_ids for given firm-year & doc_type
        s = set()
        for p in self.pages:
            if p.country != country or p.company != company:
                continue
            if doc_type and p.doc_type != doc_type:
                continue
            if year_val is not None and p.year_label is not None and p.year_label != year_val:
                continue
            s.add(p.doc_id)
        # stable order: prefer doc with most pages (for sustainability/annual)
        doc_ids = list(s)
        doc_ids.sort(key=lambda d: -self._doc_page_count.get(d, 0))
        return doc_ids

    def search_pages(
        self,
        firm_key: str,
        query_terms: List[str],
        doc_types: Optional[List[str]] = None,
        top_k: int = 10,
    ) -> List[dict]:
        country, company, year = firm_key.split("|")
        year_val = None if year == "NA" else int(year)

        terms = [t.lower() for t in query_terms if str(t).strip()]
        scored: List[Tuple[int, PageRec]] = []
        for p in self.pages:
            if p.country != country or p.company != company:
                continue
            if doc_types and p.doc_type not in doc_types:
                continue
            if year_val is not None and p.year_label is not None and p.year_label != year_val:
                continue

            low = p.text.lower()
            hit = sum(1 for t in terms if t in low)
            if hit <= 0:
                continue

            score = hit + self._year_score(year_val, p.year_label)
            scored.append((score, p))

        scored.sort(key=lambda x: (-x[0], x[1].page_index))
        out: List[dict] = []
        for score, p in scored[:top_k]:
            out.append(
                {
                    "kind": "page",
                    "doc_id": p.doc_id,
                    "file_name": p.file_name,
                    "doc_type": p.doc_type,
                    "year_label": p.year_label,
                    "page_index": p.page_index,
                    "page_uid": p.page_uid,
                    "text_source": p.text_source,
                    "is_suspected_scan": p.is_suspected_scan,
                    "extractor_warning": p.extractor_warning,
                    "score": score,
                    "preview": p.text[:520],
                }
            )
        return out

    def _table_blob(self, csv_path: str, max_rows: int) -> str:
        cache_key = f"{csv_path}|{max_rows}"
        if cache_key in self._table_blob_cache:
            return self._table_blob_cache[cache_key]

        try:
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as cf:
                reader = csv.reader(cf)
                lines: List[str] = []
                for i, row in enumerate(reader):
                    if i >= max_rows:
                        break
                    lines.append(" | ".join(row))
            blob = norm(" ".join(lines)).lower()
        except Exception:
            blob = ""

        self._table_blob_cache[cache_key] = blob
        return blob

    def search_tables(
        self,
        firm_key: str,
        query_terms: List[str],
        doc_types: Optional[List[str]] = None,
        top_k: int = 8,
        max_rows: int = 160,
    ) -> List[dict]:
        country, company, year = firm_key.split("|")
        year_val = None if year == "NA" else int(year)

        terms = [t.lower() for t in query_terms if str(t).strip()]
        scored: List[Tuple[int, TableRec]] = []

        for t in self.tables:
            if t.country != country or t.company != company:
                continue
            if doc_types and t.doc_type not in doc_types:
                continue
            if year_val is not None and t.year_label is not None and t.year_label != year_val:
                continue

            blob = self._table_blob(t.output_csv_path, max_rows=max_rows)
            if not blob:
                continue

            hit = sum(1 for term in terms if term in blob)
            if hit <= 0:
                continue

            score = hit + self._year_score(year_val, t.year_label)
            scored.append((score, t))

        scored.sort(key=lambda x: -x[0])
        out: List[dict] = []
        for score, t in scored[:top_k]:
            out.append(
                {
                    "kind": "table",
                    "doc_id": t.doc_id,
                    "file_name": t.file_name,
                    "doc_type": t.doc_type,
                    "year_label": t.year_label,
                    "sheet_name": t.sheet_name,
                    "csv_path": t.output_csv_path,
                    "csv_rel": t.output_csv_rel,
                    "score": score,
                }
            )
        return out

    def get_table_head(self, csv_path: str, n: int = 60) -> str:
        try:
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as cf:
                reader = csv.reader(cf)
                rows: List[str] = []
                for i, row in enumerate(reader):
                    if i >= n:
                        break
                    rows.append(" | ".join(row))
            return "\n".join(rows)
        except Exception:
            return ""


# ===========================
# 3) Prompts (Planner / Extractor / Critic / Verifier(A1))
# ===========================

SYSTEM = """You are an autonomous climate disclosure auditing agent.
Hard rules:

* Never invent evidence.
* Use ONLY the provided page/table blocks as evidence.
* Output JSON only when asked; do not include extra commentary outside JSON.
"""

_ALLOWED_DOC_TYPES = ["annual", "sustainability", "tcfd", "index", "assurance", "verification", "databook", "unknown"]


def planner_prompt(item: dict) -> str:
    return f"""You are Planner.

Item:

* id: {item.get('id')}
* class: {item.get('class')}
* pillar: {item.get('pillar')}
* requirement: {item.get('requirement')}
* keywords: {item.get('keywords')}

Task:
Propose a retrieval plan to find evidence for this requirement.

Return JSON ONLY with keys:

* doc_types_priority: a list ordered by priority, each in {json.dumps(_ALLOWED_DOC_TYPES)}
* query_terms: 8-15 concise terms/phrases (include synonyms and abbreviations)
* stop_condition: 1-2 lines describing what evidence would be sufficient to proceed
"""


def extractor_prompt(
    item: dict,
    candidates: List[dict],
    page_blocks: List[dict],
    table_blocks: List[dict],
) -> str:
    return f"""You are Extractor.

Goal:
From the provided blocks, extract up to 3 best evidence snippets for the checklist item.

Checklist item:

* id: {item.get('id')}
* requirement: {item.get('requirement')}

Candidates (previews):
{json.dumps(candidates, ensure_ascii=False)}

Page blocks (use ONLY these as sources):
{json.dumps(page_blocks, ensure_ascii=False)}

Table blocks (use ONLY these as sources):
{json.dumps(table_blocks, ensure_ascii=False)}

Rules:

* Do NOT invent doc_id/page_index/csv_rel/sheet_name.
* Pick evidence ONLY from the provided blocks.
* Snippet must be a direct excerpt from the block text (no fabrication).
* Keep each snippet <= 450 characters.

Return JSON ONLY with:
{{
"evidences": [
{{
"kind": "page",
"doc_id": "...",
"file_name": "...",
"doc_type": "...",
"year_label": 2024,
"page_index": 1,
"snippet": "...",
"why_relevant": "..."
}},
{{
"kind": "table",
"doc_id": "...",
"file_name": "...",
"doc_type": "...",
"year_label": 2024,
"csv_rel": "...",
"sheet_name": "...",
"row_range": "1-60",
"snippet": "...",
"why_relevant": "..."
}}
],
"evidence_strength": "weak" | "medium" | "strong",
"missing_elements": [...]
}}
"""


def critic_prompt(item: dict, evidences: List[dict]) -> str:
    adequacy = item.get("adequacy", [])
    return f"""You are Critic.

Checklist item:
* id: {item.get('id')}
* requirement: {item.get('requirement')}
* expected_adequacy_elements: {json.dumps(adequacy, ensure_ascii=False)}

Evidence (structured):
{json.dumps(evidences, ensure_ascii=False)}

Task:
Judge whether the requirement is disclosed and whether key adequacy elements are present.

Return JSON ONLY with keys:
* e_status: object with boolean flags E1..E8
  * E1: disclosed at all
  * E2: quantitative metric/value present
  * E3: unit present
  * E4: boundary/scope present (e.g., Scope 1/2/3, operations, geography)
  * E5: baseline/year or reference present
  * E6: methodology/assumptions described
  * E7: evidence is traceable (you MAY assume traceable if doc_id+page_index OR csv_rel+sheet_name are present)
  * E8: consistency/drift signal present (within-document signals such as: "restated", "revised", "recalculated", "change in methodology", "boundary changed", "scope changed", "intensity vs absolute switch", "updated emission factors")

* consistency_flags: list of short drift/consistency signals found (<= 10). Examples:
  ["restated prior-year figures", "methodology changed", "boundary expanded", "switched to intensity metric"]

* gaps: list of short phrases describing missing elements (content-level)
* adequacy_signals: list of detected signals (e.g., number, unit, boundary, baseline, methodology, time horizon, assurance, index)
* notes: short string (<= 250 chars)
"""


def verifier_prompt_a1(item: dict, evidences: List[dict]) -> str:
    return f"""You are the Verifier in an evidence-traceability pipeline for climate disclosure auditing.

YOUR ROLE IS STRICTLY LIMITED:

* You DO NOT judge whether the disclosure is sufficient, detailed, quantified, or compliant.
* You DO NOT judge adequacy, completeness, materiality, or correctness of the content.
* You ONLY validate that the provided evidence is (1) traceable and (2) non-empty.

Checklist item:

* id: {item.get('id')}
* requirement: {item.get('requirement')}

Evidences (structured list):
{json.dumps(evidences, ensure_ascii=False)}

Approval rule (A1):
APPROVE if and only if there is at least ONE evidence item that satisfies ALL:

1. snippet is present and non-empty (after trimming whitespace) and not a placeholder like "N/A" or "see above"
2. provenance is present and traceable:

   * For page evidence: must include doc_id AND page_index as an integer >= 1
   * For table evidence: must include csv_rel AND sheet_name (row_range is optional if unknown)
3. substantive snippet length >= 20 characters

DENY only for traceability failures (missing provenance fields, empty snippet, or no valid evidence).
If you deny, do NOT critique content; only state missing traceability fields.

Return JSON ONLY:
{{
"approved": true|false,
"reasons": [ ... short strings ... ],
"insufficient_evidence": true|false,
"evidence_quality": "ok" | "bad_provenance" | "empty_snippet" | "missing_fields"
}}
"""


# ===========================
# 4) Validators / Canonicalizers
# ===========================

def _is_placeholder_snippet(s: str) -> bool:
    t = (s or "").strip().lower()
    if not t:
        return True
    if t in {"n/a", "na", "none", "null"}:
        return True
    if "see above" in t or "refer above" in t:
        return True
    return False


def canonicalize_evidence(ev: Dict[str, Any], kb: Optional[KB] = None) -> Dict[str, Any]:
    kind = str(ev.get("kind") or "").strip().lower()
    if kind not in {"page", "table"}:
        if ev.get("doc_id") and ev.get("page_index") is not None:
            kind = "page"
        elif ev.get("csv_rel") or ev.get("sheet_name"):
            kind = "table"
        else:
            kind = "page"

    out: Dict[str, Any] = {
        "kind": kind,
        "snippet": str(ev.get("snippet") or ev.get("text") or "").strip(),
        "why_relevant": str(ev.get("why_relevant") or "").strip(),
        "doc_id": str(ev.get("doc_id") or "").strip(),
        "file_name": str(ev.get("file_name") or "").strip(),
        "doc_type": str(ev.get("doc_type") or "unknown").strip(),
        "year_label": safe_int_year(ev.get("year_label")),
    }

    if kind == "page":
        # page_uid may encode doc_id and page_index (e.g., "{doc_id}#p12")
        page_uid_in = str(ev.get("page_uid") or "").strip()
        if page_uid_in:
            out["page_uid"] = page_uid_in

        try:
            out["page_index"] = int(ev.get("page_index"))
        except Exception:
            out["page_index"] = None

        if (not out.get("doc_id")) and page_uid_in and "#p" in page_uid_in:
            try:
                doc_part, p_part = page_uid_in.split("#p", 1)
                doc_part = doc_part.strip()
                p_val = int(p_part.strip())
                if doc_part:
                    out["doc_id"] = doc_part
                if out.get("page_index") is None:
                    out["page_index"] = p_val
            except Exception:
                pass

        # attach page meta from KB if possible (does not affect traceability)
        if kb and out.get("doc_id") and out.get("page_index"):
            meta = kb.get_page_meta(out["doc_id"], int(out["page_index"]))
            out.update(meta)
    else:
        out["csv_rel"] = str(ev.get("csv_rel") or "").strip()
        out["sheet_name"] = str(ev.get("sheet_name") or "").strip()
        rr = str(ev.get("row_range") or "").strip()
        out["row_range"] = rr or "1-60"

    return out



def _norm_for_match(s: str) -> str:
    # Normalize for substring matching (collapse whitespace; lower)
    s = (s or "").replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def _match_evidence_to_block(ev: Dict[str, Any], page_blocks: List[dict], table_blocks: List[dict]) -> Optional[dict]:
    """
    Find the source block whose text contains ev['snippet'] (after light normalization).
    Returns the matched block dict (with provenance fields) or None.
    """
    snip = str(ev.get("snippet") or "").strip()
    if not snip:
        return None
    ns = _norm_for_match(snip)
    if len(ns) < 20:
        return None

    kind = ev.get("kind")
    if kind == "page":
        for b in page_blocks:
            bt = str(b.get("text") or "")
            if not bt:
                continue
            if ns in _norm_for_match(bt):
                return b
    elif kind == "table":
        for b in table_blocks:
            bt = str(b.get("text") or "")
            if not bt:
                continue
            if ns in _norm_for_match(bt):
                return b
    return None

def _is_snippet_from_kb(ev: Dict[str, Any], kb: KB) -> bool:
    """
    Verifies snippet is a substring of the underlying KB source (page text or table head).
    Used as a hard anti-hallucination guard.
    """
    snip = str(ev.get("snippet") or "").strip()
    if not snip:
        return False
    ns = _norm_for_match(snip)
    if len(ns) < 20:
        return False

    if ev.get("kind") == "page":
        doc_id = str(ev.get("doc_id") or "").strip()
        try:
            page_index = int(ev.get("page_index"))
        except Exception:
            return False
        if not doc_id or page_index < 1:
            return False
        src = kb.get_page(doc_id, page_index) or ""
        return ns in _norm_for_match(src)

    if ev.get("kind") == "table":
        csv_rel = str(ev.get("csv_rel") or "").strip()
        sheet = str(ev.get("sheet_name") or "").strip()
        if not csv_rel or not sheet:
            return False
        csv_path = os.path.join(kb.processed_dir, csv_rel)
        head = kb.get_table_head(csv_path, n=120) or ""
        return ns in _norm_for_match(head)

    return False
def validate_extracted(
    obj: Any,
    fallback_evidences: List[Dict[str, Any]],
    kb: KB,
    firm_key: str,
    page_blocks: List[dict],
    table_blocks: List[dict],
) -> Dict[str, Any]:
    """
    Canonicalize extracted evidence and enforce:
      1) Provenance fields are taken from KB / provided blocks (not trusted from LLM).
      2) Snippet must be a substring of its source (anti-hallucination guard).
      3) If doc_id missing, attempt deterministic backfill using page_uid or firm_key+doc_type if unique.
    """
    if not isinstance(obj, dict):
        obj = {}

    evidences = obj.get("evidences")
    if not isinstance(evidences, list):
        evidences = []

    country, company, year = firm_key.split("|")
    year_val = None if year == "NA" else int(year)

    canon: List[Dict[str, Any]] = []
    for ev in evidences:
        if not isinstance(ev, dict):
            continue

        c = canonicalize_evidence(ev, kb=kb)

        # Attempt doc_id backfill for page evidence if still missing and unique doc exists for firm-year+doc_type
        if c.get("kind") == "page" and not c.get("doc_id") and c.get("page_index") and c.get("doc_type"):
            dts = kb.find_doc_ids(country, company, year_val, str(c.get("doc_type")))
            if len(dts) == 1:
                c["doc_id"] = dts[0]

        # Match to provided blocks and override provenance from the matched block (KB-truth)
        matched = _match_evidence_to_block(c, page_blocks=page_blocks, table_blocks=table_blocks)
        if matched:
            if c.get("kind") == "page":
                # override provenance fields
                c["doc_id"] = matched.get("doc_id") or c.get("doc_id")
                c["page_index"] = matched.get("page_index") or c.get("page_index")
                c["doc_type"] = matched.get("doc_type") or c.get("doc_type")
                c["year_label"] = matched.get("year_label") if matched.get("year_label") is not None else c.get("year_label")
                c["file_name"] = matched.get("file_name") or c.get("file_name")
                c["page_uid"] = matched.get("page_uid") or c.get("page_uid")
                c["text_source"] = matched.get("text_source") or c.get("text_source")
                c["is_suspected_scan"] = matched.get("is_suspected_scan") if matched.get("is_suspected_scan") is not None else c.get("is_suspected_scan")
                c["extractor_warning"] = matched.get("extractor_warning") or c.get("extractor_warning")
            else:
                c["csv_rel"] = matched.get("csv_rel") or c.get("csv_rel")
                c["sheet_name"] = matched.get("sheet_name") or c.get("sheet_name")
                c["doc_id"] = matched.get("doc_id") or c.get("doc_id")
                c["doc_type"] = matched.get("doc_type") or c.get("doc_type")
                c["year_label"] = matched.get("year_label") if matched.get("year_label") is not None else c.get("year_label")
                c["file_name"] = matched.get("file_name") or c.get("file_name")
                c["row_range"] = matched.get("row_range") or c.get("row_range") or "1-60"

        # Hard guard: snippet must come from KB source
        if not c.get("snippet"):
            continue
        if _is_placeholder_snippet(c["snippet"]):
            continue
        if not _is_snippet_from_kb(c, kb):
            # drop hallucinated / non-source snippet
            continue

        canon.append(c)

    # If everything got dropped, use fallback evidences (these are derived from KB blocks)
    if not canon and fallback_evidences:
        canon_fb: List[Dict[str, Any]] = []
        for x in fallback_evidences:
            if not isinstance(x, dict):
                continue
            cx = canonicalize_evidence(x, kb=kb)
            if cx.get("snippet") and _is_snippet_from_kb(cx, kb):
                canon_fb.append(cx)
        canon = canon_fb

    strength = str(obj.get("evidence_strength") or "weak").strip().lower()
    if strength not in {"weak", "medium", "strong"}:
        strength = "weak"

    missing_elements = obj.get("missing_elements")
    if not isinstance(missing_elements, list):
        missing_elements = []
    missing_elements = [str(x).strip() for x in missing_elements if str(x).strip()][:10]

    return {
        "evidences": canon[:3],
        "evidence_strength": strength,
        "missing_elements": missing_elements,
    }

def validate_critic(obj: Any) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        obj = {}

    e_status = obj.get("e_status")
    if not isinstance(e_status, dict):
        e_status = {}

    def _b(key: str) -> bool:
        return bool(e_status.get(key)) is True

    norm_status = {f"E{i}": _b(f"E{i}") for i in range(1, 9)}

    gaps = obj.get("gaps")
    if not isinstance(gaps, list):
        gaps = []
    gaps = [str(x).strip() for x in gaps if str(x).strip()][:12]

    sig = obj.get("adequacy_signals")
    if not isinstance(sig, list):
        sig = []
    sig = [str(x).strip() for x in sig if str(x).strip()][:12]

    notes = str(obj.get("notes") or "").strip()[:300]

    cflags = obj.get("consistency_flags")
    if not isinstance(cflags, list):
        cflags = []
    cflags = [str(x).strip() for x in cflags if str(x).strip()][:10]

    return {
        "e_status": norm_status,
        "gaps": gaps,
        "adequacy_signals": sig,
        "consistency_flags": cflags,
        "notes": notes,
    }


def validate_verifier_a1(obj: Any) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        return {
            "approved": False,
            "insufficient_evidence": True,
            "reasons": ["verifier_output_invalid"],
            "evidence_quality": "missing_fields",
        }

    approved = bool(obj.get("approved")) is True
    insuff = bool(obj.get("insufficient_evidence")) is True

    reasons = obj.get("reasons")
    if not isinstance(reasons, list):
        reasons = []
    reasons = [str(x).strip() for x in reasons if str(x).strip()][:8]

    eq = str(obj.get("evidence_quality") or "").strip()
    if eq not in {"ok", "bad_provenance", "empty_snippet", "missing_fields"}:
        eq = "missing_fields"

    return {
        "approved": approved,
        "insufficient_evidence": insuff,
        "reasons": reasons,
        "evidence_quality": eq,
    }



# ===========================
# 4.5) Deterministic A1 gate + provenance repair (v6.1)
# ===========================

def _parse_page_uid(page_uid: str) -> Tuple[str, Optional[int]]:
    """
    Parse page_uid like "{doc_id}#p{page_index}".
    Returns (doc_id, page_index) with page_index as int if possible.
    """
    if not page_uid:
        return ("", None)
    s = str(page_uid)
    if "#p" not in s:
        return (s, None)
    doc, tail = s.split("#p", 1)
    doc = doc.strip()
    try:
        pi = int(re.sub(r"[^0-9]", "", tail) or "0")
        pi = pi if pi >= 1 else None
    except Exception:
        pi = None
    return (doc, pi)


def repair_page_provenance(ev: Dict[str, Any], kb: "KB", firm_key: str) -> Dict[str, Any]:
    """
    Fix missing/invalid provenance fields for page evidence:
    - If doc_id missing, try parse from page_uid; else infer from KB by firm_key+doc_type (most pages doc).
    - If page_index missing, try parse from page_uid.
    Does NOT invent provenance; only uses information already present in KB.
    """
    if (ev.get("kind") or "") != "page":
        return ev

    doc_id = str(ev.get("doc_id") or "").strip()
    page_uid = str(ev.get("page_uid") or "").strip()
    page_index = ev.get("page_index", None)

    # parse from page_uid if available
    if (not doc_id) or (page_index is None):
        d2, p2 = _parse_page_uid(page_uid)
        if not doc_id and d2:
            doc_id = d2
        if page_index is None and p2 is not None:
            page_index = p2

    # infer doc_id from KB if still missing
    if not doc_id:
        country, company, year = firm_key.split("|")
        year_val = None if year == "NA" else int(year)
        doc_type = str(ev.get("doc_type") or "").strip()
        cand = kb.find_doc_ids(country, company, year_val, doc_type) if doc_type else []
        if cand:
            doc_id = cand[0]

    # normalize page_index
    try:
        if page_index is not None:
            page_index = int(page_index)
            if page_index < 1:
                page_index = None
    except Exception:
        page_index = None

    ev["doc_id"] = doc_id
    ev["page_index"] = page_index

    # Attach page meta if we now have doc_id+page_index
    if doc_id and page_index:
        ev.update(kb.get_page_meta(doc_id, page_index))

    return ev


def deterministic_a1_gate(evidences: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Deterministic A1 approval:
    approve iff at least one evidence is traceable and has substantive snippet (>=20 chars).
    Returns {approved, insufficient_evidence, reasons, evidence_quality}.
    """
    if not evidences:
        return {
            "approved": False,
            "insufficient_evidence": True,
            "reasons": ["no_evidence"],
            "evidence_quality": "missing_fields",
        }

    ok_any = False
    any_has_snip = False
    any_missing_fields = False
    any_empty = False

    for ev in evidences:
        snip = str(ev.get("snippet") or "").strip()
        if snip:
            any_has_snip = True
        if _is_placeholder_snippet(snip) or len(snip) < 20:
            any_empty = True

        kind = ev.get("kind")
        if kind == "page":
            doc_id = str(ev.get("doc_id") or "").strip()
            pi = ev.get("page_index")
            if not doc_id or not isinstance(pi, int) or pi < 1:
                any_missing_fields = True
        elif kind == "table":
            csv_rel = str(ev.get("csv_rel") or "").strip()
            sheet = str(ev.get("sheet_name") or "").strip()
            if not csv_rel or not sheet:
                any_missing_fields = True

        if _evidence_traceable(ev):
            ok_any = True

    if ok_any:
        return {
            "approved": True,
            "insufficient_evidence": False,
            "reasons": ["traceable_evidence_present"],
            "evidence_quality": "ok",
        }

    # classify failure
    if not any_has_snip:
        return {
            "approved": False,
            "insufficient_evidence": True,
            "reasons": ["empty_snippet"],
            "evidence_quality": "empty_snippet",
        }
    if any_missing_fields:
        return {
            "approved": False,
            "insufficient_evidence": True,
            "reasons": ["bad_provenance_or_missing_fields"],
            "evidence_quality": "bad_provenance",
        }
    return {
        "approved": False,
        "insufficient_evidence": True,
        "reasons": ["insufficient_snippet_length_or_placeholder"],
        "evidence_quality": "empty_snippet",
    }

def derive_reason_codes(
    score: int,
    approved: bool,
    e_status: Dict[str, bool],
    evidences: List[Dict[str, Any]],
    verifier: Dict[str, Any],
) -> List[str]:
    """Derive compact 'why score is low' reason codes.

    Interpretation only; does NOT affect scoring.
    """
    codes: List[str] = []
    e_status = e_status or {}

    # Traceability / evidence problems
    if not approved:
        eq = str(verifier.get("evidence_quality") or "")
        if eq in {"bad_provenance", "missing_fields", "empty_snippet"}:
            codes.append("NO_TRACEABLE_EVIDENCE")
        if not evidences:
            codes.append("NO_EVIDENCE_FOUND")

        # Image-only / scanned pages (only meaningful if we didn't OCR them)
        for ev in evidences or []:
            if str(ev.get("kind")) != "page":
                continue
            warn = str(ev.get("extractor_warning") or "")
            scan = bool(ev.get("is_suspected_scan")) is True
            src = str(ev.get("text_source") or "")
            if (warn == "image_only_or_scanned" or scan) and src.lower() != "ocr":
                codes.append("IMAGE_ONLY_PAGE")
                break

    # Content adequacy signals (from Critic E-status)
    if score == 0:
        if not e_status.get("E1", False):
            codes.append("NOT_DISCLOSED")

    elif score == 1:
        if not e_status.get("E2", False):
            codes.append("NO_NUMBERS")
        elif e_status.get("E2", False) and not e_status.get("E3", False):
            codes.append("MISSING_UNIT")
        if not e_status.get("E6", False):
            codes.append("MISSING_METHOD")

    elif score == 2:
        if not e_status.get("E6", False):
            codes.append("MISSING_METHOD")
        if not e_status.get("E4", False):
            codes.append("MISSING_BOUNDARY_SCOPE")
        if not e_status.get("E5", False):
            codes.append("MISSING_BASELINE")

    # Dedup + cap
    seen = set()
    out: List[str] = []
    for c in codes:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out[:6]

# ===========================
# 5) Scoring (deterministic)
# ===========================

def _evidence_traceable(ev: Dict[str, Any]) -> bool:
    kind = ev.get("kind")
    snip = str(ev.get("snippet") or "").strip()
    if _is_placeholder_snippet(snip):
        return False
    if kind == "page":
        doc_id = str(ev.get("doc_id") or "").strip()
        try:
            page_index = int(ev.get("page_index"))
        except Exception:
            page_index = -1
        return bool(doc_id) and page_index >= 1 and len(snip) >= 20
    if kind == "table":
        csv_rel = str(ev.get("csv_rel") or "").strip()
        sheet = str(ev.get("sheet_name") or "").strip()
        return bool(csv_rel) and bool(sheet) and len(snip) >= 20
    return False


def compute_score(e_status: Dict[str, bool], evidences: List[Dict[str, Any]]) -> int:
    e7 = any(_evidence_traceable(ev) for ev in evidences)
    e_status = dict(e_status)
    e_status["E7"] = bool(e7)

    if not e_status.get("E1", False) or not e_status.get("E7", False):
        return 0

    score = 1
    if e_status.get("E2", False) and e_status.get("E3", False):
        score = 2

    adequacy_hits = sum(1 for k in ["E4", "E5", "E6"] if e_status.get(k, False))
    if score == 2 and adequacy_hits >= 2:
        score = 3

    return int(score)


# ===========================
# 6) Routing + targeted pages (STRICT, per user's unified logic)
# ===========================

TARGETED_RANGES = {
    "sembcorp": {
        "assurance": {2024: (18, 19), 2023: (17, 18), 2022: (15, 16)},
    },
    "keppel": {
        "assurance": {2024: (86, 88), 2023: (94, 96), 2022: (102, 104)},
        "verification": {2024: (89, 90), 2023: (97, 98), 2022: (105, 106)},
    },
}

TARGETED_BUFFER = 1  # fixed ±1
TARGETED_FILTER_TERMS = ["assurance statement", "verification statement"]  # ONLY allowed terms


@dataclass
class Route:
    doc_types: List[str]
    targeted_only: bool = False
    true_negative: bool = False
    true_negative_reason: str = ""


def route_doc_types(country: str, company: str, year_val: Optional[int], item_id: str) -> Route:
    comp = company.strip()
    comp_l = comp.lower()
    iid = str(item_id).strip().upper()

    # Special cases
    if comp_l == "agl":
        # AGL integrated report: annual only (G9 may still have assurance pdf; we allow by adding assurance/verification)
        if iid == "G9":
            return Route(doc_types=["assurance", "verification", "annual"], targeted_only=False)
        if iid in {"S14", "S15"}:
            return Route(doc_types=["annual"], targeted_only=False)
        return Route(doc_types=["annual"], targeted_only=False)

    if comp_l == "ytlps":
        if iid == "G9":
            return Route(doc_types=["sustainability"], targeted_only=True, true_negative=True,
                         true_negative_reason="TRUE_NEGATIVE_NO_EXTERNAL_ASSURANCE_CONFIRMED")
        if iid in {"S14", "S15"}:
            return Route(doc_types=["sustainability"], targeted_only=False)
        return Route(doc_types=["sustainability"], targeted_only=False)

    # Two-book default
    if iid in {"S14", "S15"}:
        return Route(doc_types=["annual"], targeted_only=False)

    if iid == "G9":
        # Prefer independent assurance/verification only.
        # If none exist, ONLY Sembcorp/Keppel fallback to targeted SR pages; others: treat as undisclosed (no SR fallback).
        if comp_l in {"sembcorp", "keppel"}:
            return Route(doc_types=["assurance", "verification"], targeted_only=True)  # targeted injection will supply SR pages
        return Route(doc_types=["assurance", "verification"], targeted_only=False)

    if iid in {"M1", "M2", "M3"}:
        # Prefer verification if exists, else assurance.
        # If none exist, ONLY Sembcorp/Keppel fallback to targeted pages (Keppel uses verification range; Sembcorp uses assurance range).
        if comp_l in {"sembcorp", "keppel"}:
            return Route(doc_types=["verification", "assurance"], targeted_only=True)  # targeted injection will supply SR pages
        return Route(doc_types=["verification", "assurance"], targeted_only=False)

    # Default for other items: SR priority + TCFD supplemental; do not include annual or index by default
    return Route(doc_types=["sustainability", "tcfd"], targeted_only=False)


def _targeted_doc_kind_for_item(company_l: str, item_id: str) -> Optional[str]:
    iid = item_id.upper()
    if company_l == "sembcorp":
        if iid in {"G9", "M1", "M2", "M3"}:
            return "assurance"  # embedded assurance statement pages in SR
    if company_l == "keppel":
        if iid == "G9":
            return "assurance"
        if iid in {"M1", "M2", "M3"}:
            return "verification"
    return None


def build_targeted_blocks(kb: KB, firm_key: str, item_id: str, block_chars: int, year_val: Optional[int]) -> List[dict]:
    country, company, _ = firm_key.split("|")
    comp_l = company.strip().lower()
    kind = _targeted_doc_kind_for_item(comp_l, item_id)
    if not kind:
        return []

    if year_val is None:
        return []

    ranges = TARGETED_RANGES.get(comp_l, {}).get(kind, {})
    if year_val not in ranges:
        return []

    start, end = ranges[year_val]
    # buffer ±1
    start_b = max(1, start - TARGETED_BUFFER)
    end_b = end + TARGETED_BUFFER

    # We inject from the sustainability report doc_id for this firm-year
    sr_doc_ids = kb.find_doc_ids(country, company, year_val, "sustainability")
    if not sr_doc_ids:
        return []

    sr_doc_id = sr_doc_ids[0]

    injected: List[dict] = []
    for pidx in range(start_b, end_b + 1):
        txt = kb.get_page(sr_doc_id, pidx)
        if not txt:
            continue
        meta = kb.get_page_meta(sr_doc_id, pidx)
        injected.append(
            {
                "kind": "page",
                "doc_id": sr_doc_id,
                "file_name": "",  # unknown here; not required for provenance
                "doc_type": "sustainability",
                "year_label": year_val,
                "page_index": pidx,
                "page_uid": meta.get("page_uid", f"{sr_doc_id}#p{pidx}"),
                "text_source": meta.get("text_source", "pdf"),
                "is_suspected_scan": meta.get("is_suspected_scan", False),
                "extractor_warning": meta.get("extractor_warning", ""),
                "text": txt[:block_chars],
                "_targeted": True,
            }
        )

    if not injected:
        return []

    # Step c: light filter/sort with ONLY "assurance statement" / "verification statement"
    def _term_hit(b: dict) -> int:
        low = (b.get("text") or "").lower()
        return sum(1 for t in TARGETED_FILTER_TERMS if t in low)

    # prioritize hits, but keep all if none hit
    hits = [_term_hit(b) for b in injected]
    if max(hits) > 0:
        injected.sort(key=lambda b: (-_term_hit(b), int(b.get("page_index", 999999))))
    else:
        injected.sort(key=lambda b: int(b.get("page_index", 999999)))

    return injected


# ===========================
# 7) Agent loop (fixed iteration; verifier does NOT guide retrieval)
# ===========================

def _make_fallback_evidences(page_blocks: List[dict], table_blocks: List[dict]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def _best_page(blocks: List[dict]) -> Optional[dict]:
        if not blocks:
            return None

        def key(b: dict):
            pi = b.get("page_index")
            try:
                pi = int(pi)
            except Exception:
                pi = 999999
            is_cover = (pi == 1)
            txt = str(b.get("text") or "")
            return (is_cover, -len(txt))

        blocks_sorted = sorted(blocks, key=key)
        return blocks_sorted[0] if blocks_sorted else None

    def _best_table(blocks: List[dict]) -> Optional[dict]:
        if not blocks:
            return None
        blocks_sorted = sorted(blocks, key=lambda b: -len(str(b.get("text") or "")))
        return blocks_sorted[0] if blocks_sorted else None

    b = _best_page(page_blocks)
    if b:
        txt = str(b.get("text") or "")
        out.append(
            {
                "kind": "page",
                "doc_id": b.get("doc_id"),
                "file_name": b.get("file_name"),
                "doc_type": b.get("doc_type"),
                "year_label": b.get("year_label"),
                "page_index": b.get("page_index"),
                "snippet": txt[:600].strip(),
                "why_relevant": "fallback: best retrieved page block (prefer non-cover + longer text)",
            }
        )

    if table_blocks and len(out) < 2:
        tb = _best_table(table_blocks)
        if tb:
            txt = str(tb.get("text") or "")
            out.append(
                {
                    "kind": "table",
                    "doc_id": tb.get("doc_id"),
                    "file_name": tb.get("file_name"),
                    "doc_type": tb.get("doc_type"),
                    "year_label": tb.get("year_label"),
                    "csv_rel": tb.get("csv_rel"),
                    "sheet_name": tb.get("sheet_name"),
                    "row_range": tb.get("row_range", "1-60"),
                    "snippet": txt[:600].strip(),
                    "why_relevant": "fallback: best retrieved table head (prefer longer text)",
                }
            )

    return out


def run_agent_for_item(
    kb: KB,
    firm_key: str,
    item: dict,
    *,
    max_iters: int = 3,
    top_k_pages: int = 10,
    top_k_tables: int = 8,
    page_blocks: int = 5,
    table_blocks: int = 2,
    block_chars: int = 1400,
) -> Dict[str, Any]:
    trace: List[Dict[str, Any]] = []

    def _meta(stage: str, it: int) -> Dict[str, Any]:
        return {"firm_key": firm_key, "item_id": item.get("id"), "stage": stage, "iter": it}

    item_id = str(item.get("id") or "").strip()
    country, company, year = firm_key.split("|")
    year_val = None if year == "NA" else int(year)

    # Planner for query terms (we DO NOT let planner drive doc_types)
    planner_failed = False
    planner_error = ""
    try:
        plan_raw = json.loads(call_llm(SYSTEM, planner_prompt(item), meta=_meta("planner", -1)))
    except Exception as _e:
        planner_failed = True
        planner_error = str(_e)[:300]
        plan_raw = {}
    terms = plan_raw.get("query_terms") or []
    if not isinstance(terms, list):
        terms = []
    terms = [str(x).strip() for x in terms if str(x).strip()]
    if len(terms) < 6:
        kw = item.get("keywords") or []
        if isinstance(kw, list):
            terms = [str(x).strip() for x in kw if str(x).strip()] + terms
        req = str(item.get("requirement") or "")
        terms = list(dict.fromkeys(terms + re.findall(r"[A-Za-z0-9][A-Za-z0-9\-_\/]+", req)))[:12]

    
    # Deterministic query augmentation (no checklist change):
    # - M-items: broaden emissions/metrics vocabulary
    # - S14/S15: broaden financial effects vocabulary (avoid overly generic terms)
    iid_u = item_id.upper()
    extra_terms: List[str] = []
    if iid_u.startswith("M"):
        extra_terms += ["scope 1", "scope 2", "scope 3", "tco2e", "nger", "emissions intensity", "co2-e"]
    if iid_u in {"S14", "S15"}:
        extra_terms += [
            "impairment",
            "provision",
            "asset retirement obligation",
            "decommissioning",
            "sensitivity",
            "notes to the financial statements",
            "notes to financial statements",
        ]
    if extra_terms:
        terms = list(dict.fromkeys(terms + extra_terms))[:20]

    # Strict routing (user's unified logic)
    route = route_doc_types(country, company, year_val, item_id)

    # YTLPS true negative for G9: short-circuit
    if route.true_negative:
        best = {
            "firm_key": firm_key,
            "item_id": item_id,
            "class": item.get("class"),
            "pillar": item.get("pillar"),
            "final_score_0_3": 0,
            "approved": False,
            "insufficient_evidence": True,
            "verifier_evidence_quality": "missing_fields",
            "verifier_reasons": [route.true_negative_reason or "TRUE_NEGATIVE"],
            "insufficient_reason": route.true_negative_reason or "TRUE_NEGATIVE",
            "reason_codes": [route.true_negative_reason or "TRUE_NEGATIVE"],
            "primary_reason": route.true_negative_reason or "TRUE_NEGATIVE",
            "e_status": {f"E{i}": False for i in range(1, 9)},
            "gaps": [route.true_negative_reason or "TRUE_NEGATIVE"],
            "adequacy_signals": [],
            "consistency_flags": [],
            "critic_notes": "",
            "evidences": [],
            "trace": [{"route": route.__dict__, "note": "true_negative_short_circuit"}],
        }
        return best

    best: Optional[Dict[str, Any]] = None
    best_score = -1
    best_approved = False

    # Fixed iterations: we keep doc_types fixed (no expansion to avoid overload)
    for it in range(max_iters):
        doc_types = route.doc_types[:] if route.doc_types else None

        # targeted injection (only for Sembcorp/Keppel on {G9,M1..M3})
        injected_blocks = build_targeted_blocks(kb, firm_key, item_id, block_chars=block_chars, year_val=year_val)

        # Retrieval:
        # - If targeted_only: do NOT do full SR fallback search. We may still search within assurance/verification docs.
        page_hits: List[dict] = []
        table_hits: List[dict] = []

        if not route.targeted_only:
            page_hits = kb.search_pages(firm_key, terms, doc_types=doc_types, top_k=top_k_pages)
            table_hits = kb.search_tables(firm_key, terms, doc_types=doc_types, top_k=top_k_tables)
        else:
            # targeted-only mode:
            # We still allow searching in independent assurance/verification docs (if doc_types includes them),
            # but we do NOT search sustainability/annual/tcfd as fallback.
            dv = [d for d in (doc_types or []) if d in {"assurance", "verification"}]
            if dv:
                page_hits = kb.search_pages(firm_key, terms, doc_types=dv, top_k=top_k_pages)
                table_hits = kb.search_tables(firm_key, terms, doc_types=dv, top_k=top_k_tables)
            else:
                page_hits = []
                table_hits = []

        # Build blocks: injected first (priority)
        p_blocks: List[dict] = []
        for b in injected_blocks:
            p_blocks.append(b)

        # Then add from hits
        for h in page_hits[:page_blocks]:
            txt = kb.get_page(h["doc_id"], int(h["page_index"]))
            p_blocks.append(
                {
                    "kind": "page",
                    "doc_id": h.get("doc_id"),
                    "file_name": h.get("file_name"),
                    "doc_type": h.get("doc_type"),
                    "year_label": h.get("year_label"),
                    "page_index": h.get("page_index"),
                    "page_uid": h.get("page_uid"),
                    "text_source": h.get("text_source"),
                    "is_suspected_scan": h.get("is_suspected_scan"),
                    "extractor_warning": h.get("extractor_warning"),
                    "text": (txt or "")[:block_chars],
                }
            )

        # Tables (unchanged)
        t_blocks: List[dict] = []
        for th in table_hits[:table_blocks]:
            head = kb.get_table_head(th["csv_path"], n=60)
            t_blocks.append(
                {
                    "kind": "table",
                    "doc_id": th.get("doc_id"),
                    "file_name": th.get("file_name"),
                    "doc_type": th.get("doc_type"),
                    "year_label": th.get("year_label"),
                    "csv_rel": th.get("csv_rel"),
                    "sheet_name": th.get("sheet_name"),
                    "row_range": "1-60",
                    "text": (head or "")[:block_chars],
                }
            )

        candidates = page_hits + table_hits

        fallback_evs = _make_fallback_evidences(p_blocks, t_blocks)
        extractor_failed = False
        extractor_error = ""
        try:
            extracted_raw = json.loads(
                call_llm(
                    SYSTEM,
                    extractor_prompt(item, candidates, p_blocks, t_blocks),
                    meta=_meta("extractor", it),
                )
            )
        except Exception as _e:
            # Deterministic fallback: do not fail the whole item.
            # validate_extracted() will use fallback_evs when evidences are empty.
            extractor_failed = True
            extractor_error = str(_e)[:300]
            extracted_raw = {}

        extracted = validate_extracted(extracted_raw, fallback_evs, kb=kb, firm_key=firm_key, page_blocks=p_blocks, table_blocks=t_blocks)
        evidences = extracted["evidences"]
        # v6.1: repair missing provenance (especially doc_id) deterministically before scoring/verifying
        repaired: List[Dict[str, Any]] = []
        for _ev in evidences:
            _ev = canonicalize_evidence(_ev, kb=kb)
            if _ev.get("kind") == "page":
                _ev = repair_page_provenance(_ev, kb=kb, firm_key=firm_key)
            repaired.append(_ev)
        evidences = repaired

        critic_failed = False
        critic_error = ""
        try:
            critic_raw = json.loads(call_llm(SYSTEM, critic_prompt(item, evidences), meta=_meta("critic", it)))
        except Exception as _e:
            critic_failed = True
            critic_error = str(_e)[:300]
            critic_raw = {}
        critic_raw.setdefault("e_status", {})["E7"] = any(_evidence_traceable(ev) for ev in evidences)
        critic = validate_critic(critic_raw)
        score = compute_score(critic["e_status"], evidences)

        verifier = deterministic_a1_gate(evidences)

        approved = bool(verifier.get("approved")) is True
        insuff = bool(verifier.get("insufficient_evidence")) is True

        reason_codes = derive_reason_codes(score, approved, critic.get("e_status", {}), evidences, verifier)
        primary_reason = reason_codes[0] if reason_codes else ""

        # Optional: simple insufficient reason hint (does NOT affect scoring)
        insufficient_reason = ""
        if not approved:
            # If we had targeted blocks and still no evidence, label targeted_miss
            if injected_blocks and (not evidences):
                insufficient_reason = "TARGETED_PAGES_NO_EVIDENCE"
            elif (not injected_blocks) and route.targeted_only and (not evidences):
                insufficient_reason = "NO_INDEPENDENT_ASSURANCE_OR_VERIFICATION"
            else:
                insufficient_reason = "INSUFFICIENT_EVIDENCE"

        trace.append(
            {
                "iter": it,
                "route": route.__dict__,
                "doc_types": doc_types,
                "terms": terms,
                "planner_failed": planner_failed,
                "planner_error": planner_error,
                "injected_pages_n": len(injected_blocks),
                "page_hits_n": len(page_hits),
                "table_hits_n": len(table_hits),
                "extractor_failed": extractor_failed,
                "extractor_error": extractor_error,
                "extracted": extracted,
                "critic_failed": critic_failed,
                "critic_error": critic_error,
                "critic": critic,
                "computed_score_0_3": score,
                "verifier": verifier,
                "insufficient_reason_hint": insufficient_reason,
            }
        )

        if approved:
            if (not best_approved) or score > best_score:
                best_approved = True
                best_score = score
                best = {
                    "firm_key": firm_key,
                    "item_id": item_id,
                    "class": item.get("class"),
                    "pillar": item.get("pillar"),
                    "final_score_0_3": score,
                    "approved": True,
                    "insufficient_evidence": insuff,
                    "verifier_evidence_quality": verifier.get("evidence_quality"),
                    "verifier_reasons": verifier.get("reasons", []),
                    "insufficient_reason": "",
                    "reason_codes": reason_codes,
                    "primary_reason": primary_reason,
                    "e_status": critic.get("e_status", {}),
                    "gaps": critic.get("gaps", []),
                    "adequacy_signals": critic.get("adequacy_signals", []),
                    "consistency_flags": critic.get("consistency_flags", []),
                    "critic_notes": critic.get("notes", ""),
                    "evidences": evidences,
                    "trace": trace,
                }
        else:
            if not best_approved:
                cur_rank = (len(evidences), score)
                best_rank = (len(best["evidences"]), best.get("final_score_0_3", 0)) if best else (-1, -1)
                if best is None or cur_rank > best_rank:
                    best_score = score
                    best = {
                        "firm_key": firm_key,
                        "item_id": item_id,
                        "class": item.get("class"),
                        "pillar": item.get("pillar"),
                        "final_score_0_3": 0,
                        "approved": False,
                        "insufficient_evidence": True,
                        "verifier_evidence_quality": verifier.get("evidence_quality"),
                        "verifier_reasons": verifier.get("reasons", []),
                        "insufficient_reason": insufficient_reason or "INSUFFICIENT_EVIDENCE",
                        "reason_codes": reason_codes,
                        "primary_reason": primary_reason,
                        "e_status": critic.get("e_status", {}),
                        "gaps": critic.get("gaps", []),
                        "adequacy_signals": critic.get("adequacy_signals", []),
                        "consistency_flags": critic.get("consistency_flags", []),
                        "critic_notes": critic.get("notes", ""),
                        "evidences": evidences,
                        "trace": trace,
                    }

    if best is None:
        best = {
            "firm_key": firm_key,
            "item_id": item_id,
            "class": item.get("class"),
            "pillar": item.get("pillar"),
            "final_score_0_3": 0,
            "approved": False,
            "insufficient_evidence": True,
            "verifier_evidence_quality": "missing_fields",
            "verifier_reasons": ["no_result"],
            "insufficient_reason": "NO_RESULT",
            "reason_codes": ["NO_RESULT"],
            "primary_reason": "NO_RESULT",
            "e_status": {f"E{i}": False for i in range(1, 9)},
            "gaps": ["no_result"],
            "adequacy_signals": [],
            "consistency_flags": [],
            "critic_notes": "",
            "evidences": [],
            "trace": trace,
        }

    return best


# ===========================
# 8) Resume + outputs
# ===========================

def _load_done_pairs(scores_path: str) -> set:
    done = set()
    if not os.path.exists(scores_path):
        return done
    try:
        with open(scores_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    fk = str(obj.get("firm_key", ""))
                    iid = str(obj.get("item_id", ""))
                    if fk and iid:
                        done.add((fk, iid))
                except Exception:
                    continue
    except Exception:
        return done
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed_dir", default="processed")
    ap.add_argument("--checklist", required=True)
    ap.add_argument("--out_dir", default="out_agent")
    ap.add_argument("--max_iters", type=int, default=3)
    ap.add_argument("--limit_firms", type=int, default=0, help="0=all")
    ap.add_argument("--resume", action="store_true", help="resume from existing scores.jsonl")
    ap.add_argument("--no_resume", action="store_true", help="disable resume (overwrite output files)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Robustness knobs (can be overridden by env):
    #   export LLM_MAX_RETRIES=2
    #   export LLM_MAX_REPAIRS=2
    print(f"[v6.6] LLM_MAX_RETRIES={LLM_MAX_RETRIES}, LLM_MAX_REPAIRS={LLM_MAX_REPAIRS} (override via env if needed)")
    print(f"LLM_MAX_RETRIES={LLM_MAX_RETRIES}  LLM_MAX_REPAIRS={LLM_MAX_REPAIRS}")
    _set_audit_path(os.path.join(args.out_dir, "llm_io.jsonl"))

    kb = KB(args.processed_dir)
    kb.load()

    checklist = load_jsonl(args.checklist)

    firm_keys = set()
    for p in kb.pages:
        firm_keys.add(f"{p.country}|{p.company}|{p.year_label if p.year_label is not None else 'NA'}")
    for t in kb.tables:
        firm_keys.add(f"{t.country}|{t.company}|{t.year_label if t.year_label is not None else 'NA'}")

    firm_keys = sorted(firm_keys)
    if args.limit_firms and args.limit_firms > 0:
        firm_keys = firm_keys[: args.limit_firms]

    scores_path = os.path.join(args.out_dir, "scores.jsonl")
    evidence_path = os.path.join(args.out_dir, "evidence.jsonl")
    trace_path = os.path.join(args.out_dir, "trace.log")
    error_path = os.path.join(args.out_dir, "errors.jsonl")

    do_resume = args.resume and (not args.no_resume)
    if not do_resume:
        for pth in (scores_path, evidence_path, trace_path, error_path):
            if os.path.exists(pth):
                os.remove(pth)

    done_pairs = _load_done_pairs(scores_path) if do_resume else set()

    jobs = [(fk, item) for fk in firm_keys for item in checklist]
    iterator = jobs
    if tqdm is not None:
        iterator = tqdm(jobs, total=len(jobs), desc="agent", unit="job")  # type: ignore

    with open(scores_path, "a", encoding="utf-8") as sf, open(
        evidence_path, "a", encoding="utf-8"
    ) as ef, open(trace_path, "a", encoding="utf-8") as tf, open(error_path, "a", encoding="utf-8") as erf:
        for fk, item in iterator:  # type: ignore
            item_id = str(item.get("id"))
            if do_resume and (fk, item_id) in done_pairs:
                continue

            t0 = time.time()
            try:
                result = run_agent_for_item(
                    kb,
                    fk,
                    item,
                    max_iters=args.max_iters,
                    top_k_pages=10,
                    top_k_tables=8,
                    page_blocks=5,
                    table_blocks=2,
                    block_chars=1400,
                )
                runtime_sec = round(time.time() - t0, 3)

                rec = {
                    "firm_key": fk,
                    "item_id": item_id,
                    "class": result.get("class"),
                    "pillar": result.get("pillar"),
                    "final_score_0_3": int(result.get("final_score_0_3") or 0),
                    "approved": bool(result.get("approved")) is True,
                    "insufficient_evidence": bool(result.get("insufficient_evidence")) is True,
                    "verifier_evidence_quality": result.get("verifier_evidence_quality"),
                    "verifier_reasons": result.get("verifier_reasons", []),
                    "insufficient_reason": result.get("insufficient_reason", ""),
                    "reason_codes": result.get("reason_codes", []),
                    "primary_reason": result.get("primary_reason", ""),
                    "e_status": result.get("e_status", {}),
                    "gaps": result.get("gaps", []),
                    "adequacy_signals": result.get("adequacy_signals", []),
                    "consistency_flags": result.get("consistency_flags", []),
                    "critic_notes": result.get("critic_notes", ""),
                    "evidence_count": len(result.get("evidences", []) or []),
                    "runtime_sec": runtime_sec,
                }
                sf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sf.flush()

                for idx, ev in enumerate(result.get("evidences", []) or []):
                    ev = canonicalize_evidence(ev, kb=kb)
                    ef.write(
                        json.dumps(
                            {
                                "firm_key": fk,
                                "item_id": item_id,
                                "evidence_index": idx,
                                **ev,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                ef.flush()

                tf.write(
                    json.dumps(
                        {"firm_key": fk, "item_id": item_id, "trace": result.get("trace", [])},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                tf.flush()

                done_pairs.add((fk, item_id))

            except Exception as e:
                erf.write(
                    json.dumps(
                        {
                            "firm_key": fk,
                            "item_id": item_id,
                            "error": str(e)[:800],
                            "time": time.time(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                erf.flush()

    print("Done.")
    print("scores:", scores_path)
    print("evidence:", evidence_path)
    print("trace:", trace_path)
    print("errors:", error_path)
    print("llm_io:", os.path.join(args.out_dir, "llm_io.jsonl"))


if __name__ == "__main__":
    main()


# python Step3_Agents.py --processed_dir .\Step2_out_KB --checklist .\checklist.jsonl --out_dir .\Step3_out_Agents --max_iters 3
# python Step3_Agents.py --processed_dir .\Step2_out_KB --checklist .\checklist.jsonl --out_dir .\Step3_out_Agents --max_iters 3 --resume
