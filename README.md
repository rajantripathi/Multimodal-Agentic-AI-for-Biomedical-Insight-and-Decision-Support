# Multimodal Agentic AI for Biomedical Insight and Decision Support

## Disclaimer
This project is a **research/competition prototype only** and is **not for clinical diagnosis, treatment, or medical decision-making**.

## What This Is
This repository provides a local, offline-capable prototype for multimodal biomedical insight generation using isolated modality agents and a verifier layer.

## Architecture
```
Case Input
  |-- vision_agent ------|
  |-- ehr_agent ---------|
  |-- genomics_agent ----|--> verifier_agent --> final JSON + audit trail
  |-- literature_agent --|
```

Rules:
- Agents do not communicate with each other.
- Verifier is the only consumer of agent outputs.
- All outputs are strict Pydantic schemas and JSON-serializable.
- No invented citations. Literature evidence must come from retrieved local corpus documents.

## Install
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python -m orchestrator.run sample_cases/case_01
python -m demo.run_case sample_cases/case_01
streamlit run apps/streamlit_app.py
```

## Result UI
- The Streamlit app shows a summary-first view for end users:
  - top metrics (consensus findings, contradictions, missing info, fallback used)
  - readable consensus finding cards with score/rationale/evidence
  - highlighted contradiction blocks with severity
  - uncertainty callout and key message
- Technical details remain available under collapsed sections:
  - `Audit Trail (by modality)`
  - `Final JSON (Advanced)`
- JSON download remains unchanged for traceability.
- UI uses user-friendly source labels (e.g., `uploaded_image`, `uploaded_genomics.csv`) while preserving original raw sources in the downloadable JSON.

## Test
```bash
pytest -q
python -m eval.smoke_test
```

## Plugging in Real Data/Models Later
- Replace mock logic in `agents/vision_agent.py`, `agents/ehr_agent.py`, and `agents/genomics_agent.py`.
- Keep schema contracts unchanged.
- Optional retrieval acceleration can be added via Chroma/FAISS integration.
- Optional transformers hooks can be enabled later without default heavy downloads.

## Demo Fallback Behavior
- If uploaded genomics input is missing, empty, unparseable, or header-only, the pipeline uses demo fallback data at `sample_cases/case_01/genomics.csv`.
- Fallback is explicitly recorded in `audit_trail.genomics.metadata` with:
  - `genomics_source = "fallback_demo"`
  - `fallback_used = true`
  - `original_genomics_path`
  - `genomics_effective_path = "genomics.csv"` (canonical)
  - `effective_genomics_path = "genomics.csv"` (compatibility field)
  - `fallback_reason`
- Fallback findings are clearly labeled as: `Demo fallback genomics signal (not from uploaded file): ...`.
