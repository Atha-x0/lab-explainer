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

# Grounded Multilingual Explanation of Lab Reports and Chest X-ray Photographs

**Version 3 (B.Tech AIML Final Year Research Prototype)**

> *"A checked source decides the facts; the LLM only explains them."*

- **Module 1 (Lab Values):** Fasting glucose, 2-hour OGTT glucose, and HbA1c. A deterministic PostgreSQL-backed **Rule Engine** decides all `finding` rows. (LFT, CBC, and Lipid are future work.)
- **Module 2 (Chest X-ray Photographs — main ML work):** Phone photo of an adult frontal chest X-ray film. A **trained ML model** outputs predictions for 3 findings (`cardiomegaly`, `pleural effusion`, `consolidation`), calibration, abstention (`"can't tell"`), and a **Grad-CAM** attention heatmap.
- **Explanation & Verifier:** A free LLM fallback chain (Gemini, Groq, OpenRouter) explains the verified facts in English, Hindi, or Marathi. A deterministic verifier checks numbers, decisions, uncertainty/negation phrasing, required headers, and banned claims before display.

> **Safety Notice:** This tool is an educational/research prototype and **not** a medical device or diagnosis. It does not recommend medicines or doses, does not claim an X-ray is "normal", and must not be used for real patient decisions. Always consult a qualified clinician.

## Project Structure
- `app.py` — Streamlit web app (Consent, Lab Values, X-ray Upload/Crop/Retake, Results, Grad-CAM, Trends)
- `core/` — DB, unit conversion, rule engine, prompt builder, LLM adapter, verifier, safe templates, local OCR
- `ml/` — Module 2 ML pipeline (split, dataset, photo augmentations, training, calibration, abstention, quality gate, Grad-CAM)
- `sql/` — PostgreSQL schema (Supabase-compatible) and draft seed rules
- `eval/` — Experiment scripts (`E1`–`E7`) and synthetic test case exports
- `tests/` — `pytest` test suite
- `notebooks/` — Kaggle / Google Colab GPU notebooks for Module 2 training
- `data/` — Local dataset placeholder (gitignored; never commit images or datasets)

## Setup & Tests
```bash
pip install -r requirements.txt
# Optional, for Module 2 ML training/inference:
pip install -r requirements-ml.txt

pytest -v
```

## Privacy & Dataset Rules
- Never commit dataset archives, patient images, API keys, or `.env` files.
- Never upload real patient images or dataset images to free LLM APIs.
- All real-world Indian film collection requires institutional ethics approval, written consent, de-identification, and radiologist labels.
