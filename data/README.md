# Datasets (Not Committed to Git)

All files in this folder (except this `README.md`) are ignored by Git via `.gitignore`.

## Required / Optional Datasets (V3 Spec)
1. **CheXpert (small)** — Training and validation (patient-wise split). Apply via Stanford AIMI / Redivis under research-use terms.
2. **CheXphoto** — Phone-photo training and testing (derived from CheXpert; split by `patient_ID` to avoid leakage).
3. **NIH ChestX-ray14** *(optional)* — External digital test set (check label mapping carefully).
4. **Indian film photos** *(final external test only)* — Aim 50–100 de-identified photos; requires institutional ethics approval, written consent, and radiologist labels.
5. **Synthetic lab values** — Module 1 testing only.

**Rules:**
- Read and accept each dataset's terms before downloading.
- Never commit dataset archives, images, or patient photos to GitHub.
- Never upload dataset images or patient photos to free LLM APIs.
