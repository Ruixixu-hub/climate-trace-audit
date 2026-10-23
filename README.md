# Climate Trace Audit

**Evidence-based assessment of corporate climate disclosures, with every score traceable to a source page.**

Self-initiated research project by Ruixi Xu (Accounting and Finance, XJTLU / University of Liverpool), supervised by Dr Ren Zhao, January–March 2026.

> **Status: preliminary.** The scores below are automated outputs of this pipeline. They have not been independently validated, and they do not show whether any company's climate claims are true. They measure how well the disclosed evidence supports each requirement.

## Research question

Can a structured, agent-based review assess whether corporate climate disclosures are **complete, adequately supported and verifiable**, while recording the evidence behind every judgement?

Most disclosure studies count keywords or check whether a topic is mentioned. This project asks a stricter question, the one an assurance reviewer would ask: is there specific, quantified and traceable evidence behind each disclosure?

## Scope

| | |
|---|---|
| Industry | Electricity utilities (emissions, transition plans and climate risk are central to the business) |
| Companies | Singapore: Keppel, Sembcorp, YTL PowerSeraya (YTLPS) · Hong Kong: CLP, HK Electric Investments (HKEI) · Australia: Origin, AGL |
| Years | 2022, 2023, 2024: **21 company-years** |
| Documents | Sustainability reports, annual reports, TCFD reports, assurance and verification statements, disclosure indices and data books |
| Framework | 60-item checklist (42 required, 18 supplementary) built on the four TCFD pillars, with an IFRS S2 layer |

## How it works

![Pipeline flowchart](docs/pipeline_flowchart.png)

| Step | Script | What it does | Output |
|---|---|---|---|
| 1. Manifest | `Step1_Manifest.py` | Inventories every source file with country, company, year, period and document type | `Step1_manifest.csv` |
| 2. Knowledge base | `Step2_Knowledge_Base.py` | Extracts page-level text and tables from PDF and Excel files (OCR for scanned pages), keeping provenance | `Step2_out_KB/` |
| 3. Assessment | `Step3_Agents.py` | For each company-year and checklist item: a **Planner** sets the search plan, an **Extractor** selects up to three evidence snippets, and a **Critic** judges the adequacy elements. Evidence must pass a traceability gate before it can be scored | `Step3_out_Agents/` (scores, evidence, full LLM input/output log, trace) |
| 4. Aggregation | `Step4_Aggregate.py`, `Step4_Visualize.py` | Company-year, item and pillar summaries, gap and reason-code counts, drift flags and figures | `Step4_out_aggregate/`, `Step4_out_figs/` |

### Scoring

Each item is checked against eight adequacy elements:

| Code | Element | Code | Element |
|---|---|---|---|
| E1 | Disclosed at all | E5 | Baseline year or reference |
| E2 | Quantitative value | E6 | Methodology or assumptions |
| E3 | Unit | E7 | Traceable evidence (document and page) |
| E4 | Boundary or scope | E8 | Consistency / drift signal (reported separately) |

| Score | Meaning |
|---|---|
| 0 | Not disclosed, or no traceable evidence |
| 1 | Qualitative disclosure only |
| 2 | Quantified, but incomplete |
| 3 | Quantified and adequately supported |

**Controls built into the pipeline**

- No score without a traceable source: evidence must have a non-empty snippet and a valid document and page reference.
- Snippets are checked against the source text. Missing provenance is repaired, or the evidence is discarded.
- Evidence taken from a different reporting year is flagged, not silently used.
- Every model call is logged (`llm_io.jsonl`) and the model runs with temperature 0, so results can be reviewed and re-run.

## Preliminary findings

Across the 42 required items and 21 company-years (from `Step4_out_aggregate/scores_firm_year.csv`):

| Measure | Definition | Average share of items |
|---|---|---|
| Completeness | Score of 1 or more | 80% |
| Adequacy | Score of 2 or more | 12% |
| Verifiability | Score of 3 | 4% |

1. **Disclosure presence far exceeds adequacy and verifiability.** Most required items are mentioned somewhere, but few come with quantified, scoped and methodologically explained evidence.
2. **Recurring gaps** are missing methodology, quantities, units, boundaries and baseline years.
3. **Cross-year evidence matters.** Some HKEI assessments drew on evidence from another reporting year. These are flagged, so that a real change in reporting can be told apart from a retrieval artefact.

### Limitations

- **The rubric shapes the result.** A score of 2 requires a number and a unit, so qualitative items such as board oversight can be informative and still score low. Part of the gap between completeness and adequacy may come from the rubric rather than the disclosures.
- A score of 3 means the disclosure is well supported. It does not mean the information has been externally assured.
- Retrieval can pick evidence that sounds relevant but is insufficient. The scores have not been checked against a manual review.

## Running the pipeline

Requirements: Python 3, `pymupdf`, `pandas`, `matplotlib`, `requests`, and a local [Ollama](https://ollama.com) server. The default model is `qwen2.5:7b-instruct`; set `OLLAMA_URL` and `OLLAMA_MODEL` to change it.

```bash
python Step1_Manifest.py original_dataset Step1_manifest.csv
python Step2_Knowledge_Base.py --dataset_root original_dataset --manifest Step1_manifest.csv --out_dir Step2_out_KB
python Step3_Agents.py --processed_dir Step2_out_KB --checklist checklist.jsonl --out_dir Step3_out_Agents
python Step4_Aggregate.py --agent_out Step3_out_Agents --checklist checklist.jsonl --out_dir Step4_out_aggregate
python Step4_Visualize.py --step4_out Step4_out_aggregate --out_dir Step4_out_figs
```

The outputs of each step are already in the repository, so the results can be inspected without re-running the model.

## Repository structure

```
checklist.jsonl          60-item checklist (id, pillar, requirement, source reference, adequacy elements, keywords)
original_dataset/        Source reports by country and company
Step1_* … Step4_*        Scripts and their outputs, in pipeline order
docs/                    Pipeline flowchart
```

## Acknowledgements

Supervised by Dr Ren Zhao, Xi'an Jiaotong-Liverpool University. Company reports are the property of their publishers and are included only for research reproducibility.
