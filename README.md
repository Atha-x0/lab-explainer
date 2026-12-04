---
title: Rule-Grounded Lab Report Explainer
emoji: 🧪
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.38.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# Rule-Grounded Multilingual Lab Report Explainer

A neuro-symbolic web system where a deterministic PostgreSQL-backed **Rule Engine** decides all medical facts (`finding` rows), a free **LLM fallback chain** generates plain-language explanations in English, Hindi, or Marathi from those facts alone, and a **Verifier** checks numeric faithfulness, flag consistency, required headers, and clinical safety before display.

> **Disclaimer:** This tool is an educational/research prototype and **not** a medical device or diagnosis. Always consult your doctor.

## Project Structure
- `app.py` — Streamlit web app (Manual Add, Local OCR + Confirm, Results, Trends)
- `sql/schema.sql` — PostgreSQL schema (Supabase-compatible)
- `sql/seed_rules.sql` — Placeholder draft rules for glucose & HbA1c (must be clinician-reviewed)
- `core/` — DB, unit conversion, rule engine, prompt builder, LLM adapter, verifier, safe templates, local OCR
- `packages.txt` — System dependency (`tesseract-ocr`) for Hugging Face Spaces photo OCR
- `tests/` — `pytest` suite

## Running Tests
```bash
pytest -v
```
