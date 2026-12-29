"""Streamlit web app for Rule-Grounded Multilingual Lab Report Explanation (Section 9)."""

import os
import secrets
from datetime import date

import pandas as pd
import streamlit as st
from sqlalchemy import select

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.models import Finding, Report, TestCatalog
from core.ocr import OCRUnavailableError, extract_text_from_file, find_unsupported_tests, parse_lab_values_from_text
from core.pipeline import LabInputItem, run_explanation_pipeline
from core.units import UnknownUnitError

st.set_page_config(
    page_title="Rule-Grounded Lab Report Explainer",
    page_icon="🧪",
    layout="wide",
)

FLAG_COLORS = {
    "normal": "#1e7e34",
    "low": "#0d6efd",
    "high": "#d97706",
    "very_high": "#dc2626",
    "unknown": "#6c757d",
}


@st.cache_resource
def get_db_session_factory():
    engine = create_db_engine()
    init_db(engine)
    factory = get_session_factory(engine)
    with factory() as session:
        seed_prototype_data(session)
    return factory


def render_disclaimer() -> None:
    st.warning(
        "**Disclaimer:** This tool is for educational and informational support only. "
        "It is **not a medical diagnosis**, never recommends medicines or doses, and never replaces your doctor. "
        "If you are already diagnosed or on treatment, your doctor sets personal targets that may differ from screening ranges."
    )


def main() -> None:
    st.title("🧪 Rule-Grounded Multilingual Lab Report Explainer")
    render_disclaimer()

    SessionLocal = get_db_session_factory()
    app_mode = os.getenv("APP_MODE", "prototype")
    st.caption(f"Mode: `{app_mode}` | Languages: English, Hindi, Marathi | Database-backed rule engine")

    with SessionLocal() as session:
        tests = session.scalars(select(TestCatalog).order_by(TestCatalog.test_id.asc())).all()
        test_by_name = {t.name: t for t in tests}

    tab_explain, tab_xray, tab_trends = st.tabs(
        ["Explain Lab Report", "Chest X-ray (V3 Research)", "Trends"]
    )

    with tab_explain:
        col_meta1, col_meta2, col_meta3, col_meta4, col_meta5 = st.columns(5)
        with col_meta1:
            language = st.selectbox("Explanation Language", ["English", "Hindi", "Marathi"])
        with col_meta2:
            age_band = st.selectbox(
                "Age Band", ["Select...", "18-29", "30-39", "40-49", "50-59", "60+", "Prefer not to say"]
            )
        with col_meta3:
            sex = st.selectbox("Sex", ["Select...", "M", "F", "Prefer not to say"])
        with col_meta4:
            pregnant = st.selectbox("Are you pregnant?", ["Select...", "No", "Yes", "Unsure"])
        with col_meta5:
            if "anon_user_id" not in st.session_state:
                st.session_state.anon_user_id = f"anon-{secrets.token_urlsafe(12)}"
            anon_user_id = st.text_input(
                "Anonymous ID (auto-generated)", value=st.session_state.anon_user_id, disabled=True
            )
            st.caption("Save this code to see your trends later.")

        input_mode = st.radio(
            "How would you like to enter your report?",
            ["Manual Add", "Photo / PDF Import (Local OCR + Confirm)"],
            horizontal=True,
        )

        # Initialize prefill state for the confirm-values form (no default values, no pre-ticked tests)
        if "prefill" not in st.session_state:
            st.session_state.prefill = {
                "use_fpg": False,
                "fpg_val": None,
                "fpg_unit": "mg/dL",
                "fpg_low": None,
                "fpg_high": None,
                "use_hba1c": False,
                "hba1c_val": None,
                "hba1c_unit": "%",
                "hba1c_low": None,
                "hba1c_high": None,
                "use_ogtt": False,
                "ogtt_val": None,
                "ogtt_unit": "mg/dL",
                "ogtt_low": None,
                "ogtt_high": None,
            }
        if "ocr_processed" not in st.session_state:
            st.session_state.ocr_processed = False

        if input_mode == "Manual Add":
            if st.button("Load Synthetic Sample (FPG 132 mg/dL, HbA1c 7.2%)"):
                st.session_state.prefill.update(
                    {
                        "use_fpg": True,
                        "fpg_val": 132.0,
                        "fpg_unit": "mg/dL",
                        "use_hba1c": True,
                        "hba1c_val": 7.2,
                        "hba1c_unit": "%",
                    }
                )
        else:
            st.info(
                "Your file is processed on the app server and is **never** sent to any LLM. "
                "Uploaded files are processed in memory and are not saved. "
                "On mobile, tap **Browse files** to take a photo directly with your camera or pick a PDF."
            )
            uploaded = st.file_uploader(
                "Upload Lab Report (JPG, PNG, or PDF)",
                type=["png", "jpg", "jpeg", "pdf"],
            )
            if uploaded is not None and st.button("Scan Report with Local OCR"):
                try:
                    with st.spinner("Scanning report on app server..."):
                        raw_text = extract_text_from_file(uploaded.getvalue(), uploaded.name)
                        candidates = parse_lab_values_from_text(raw_text)
                        unsupported = find_unsupported_tests(raw_text)
                    st.session_state.ocr_processed = True
                    with st.expander("Raw OCR Text (Server Only — Not Sent to LLM)"):
                        st.text(raw_text or "(No text detected)")
                    if unsupported:
                        st.warning(
                            f"Unsupported test(s) detected and skipped (not mapped to OGTT): {', '.join(unsupported)}."
                        )
                    if not candidates:
                        st.warning(
                            "Could not auto-detect supported glucose or HbA1c lines. Please enter or adjust the values below."
                        )
                    else:
                        by_name = {c.test_name: c for c in candidates}
                        if "Fasting plasma glucose" in by_name:
                            c = by_name["Fasting plasma glucose"]
                            st.session_state.prefill.update(
                                {
                                    "use_fpg": True,
                                    "fpg_val": float(c.value),
                                    "fpg_unit": c.unit if c.unit in ("mg/dL", "mmol/L") else "mg/dL",
                                    "fpg_low": float(c.lab_range_low) if c.lab_range_low is not None else None,
                                    "fpg_high": float(c.lab_range_high) if c.lab_range_high is not None else None,
                                }
                            )
                        if "HbA1c" in by_name:
                            c = by_name["HbA1c"]
                            st.session_state.prefill.update(
                                {
                                    "use_hba1c": True,
                                    "hba1c_val": float(c.value),
                                    "hba1c_unit": "%",
                                    "hba1c_low": float(c.lab_range_low) if c.lab_range_low is not None else None,
                                    "hba1c_high": float(c.lab_range_high) if c.lab_range_high is not None else None,
                                }
                            )
                        if "2-hour post-load glucose (OGTT)" in by_name:
                            c = by_name["2-hour post-load glucose (OGTT)"]
                            st.session_state.prefill.update(
                                {
                                    "use_ogtt": True,
                                    "ogtt_val": float(c.value),
                                    "ogtt_unit": c.unit if c.unit in ("mg/dL", "mmol/L") else "mg/dL",
                                    "ogtt_low": float(c.lab_range_low) if c.lab_range_low is not None else None,
                                    "ogtt_high": float(c.lab_range_high) if c.lab_range_high is not None else None,
                                }
                            )
                        st.success(
                            f"Detected {len(candidates)} test(s). Please **confirm or edit** the values below before explaining."
                        )
                except OCRUnavailableError as exc:
                    st.error(str(exc))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not read file: {exc}")

        show_confirm_form = (input_mode == "Manual Add") or st.session_state.get("ocr_processed", False)
        submitted = False
        if show_confirm_form:
            pf = st.session_state.prefill
            st.subheader("Confirm Lab Values")
            with st.form("lab_values_form"):
                c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
                with c1:
                    use_fpg = st.checkbox("Fasting plasma glucose", value=pf["use_fpg"])
                with c2:
                    fpg_val = st.number_input(
                        "FPG Value", min_value=0.0, max_value=2000.0, value=pf["fpg_val"], step=1.0, placeholder="Enter value"
                    )
                with c3:
                    fpg_unit = st.selectbox(
                        "FPG Unit", ["mg/dL", "mmol/L"], index=0 if pf["fpg_unit"] == "mg/dL" else 1, key="fpg_unit"
                    )
                with c4:
                    fpg_lab_low = st.number_input("Lab Low (opt)", min_value=0.0, value=pf["fpg_low"], key="fpg_low", placeholder="Optional")
                with c5:
                    fpg_lab_high = st.number_input("Lab High (opt)", min_value=0.0, value=pf["fpg_high"], key="fpg_high", placeholder="Optional")

                c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
                with c1:
                    use_hba1c = st.checkbox("HbA1c", value=pf["use_hba1c"])
                with c2:
                    hba1c_val = st.number_input(
                        "HbA1c Value", min_value=0.0, max_value=30.0, value=pf["hba1c_val"], step=0.1, placeholder="Enter value"
                    )
                with c3:
                    hba1c_unit = st.selectbox("HbA1c Unit", ["%"], key="hba1c_unit")
                with c4:
                    hba1c_lab_low = st.number_input("Lab Low (opt)", min_value=0.0, value=pf["hba1c_low"], key="hba1c_low", placeholder="Optional")
                with c5:
                    hba1c_lab_high = st.number_input("Lab High (opt)", min_value=0.0, value=pf["hba1c_high"], key="hba1c_high", placeholder="Optional")

                c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
                with c1:
                    use_ogtt = st.checkbox("2-hour post-load glucose (OGTT)", value=pf["use_ogtt"])
                with c2:
                    ogtt_val = st.number_input(
                        "OGTT Value", min_value=0.0, max_value=2000.0, value=pf["ogtt_val"], step=1.0, placeholder="Enter value"
                    )
                with c3:
                    ogtt_unit = st.selectbox(
                        "OGTT Unit", ["mg/dL", "mmol/L"], index=0 if pf["ogtt_unit"] == "mg/dL" else 1, key="ogtt_unit"
                    )
                with c4:
                    ogtt_lab_low = st.number_input("Lab Low (opt)", min_value=0.0, value=pf["ogtt_low"], key="ogtt_low", placeholder="Optional")
                with c5:
                    ogtt_lab_high = st.number_input("Lab High (opt)", min_value=0.0, value=pf["ogtt_high"], key="ogtt_high", placeholder="Optional")

                submitted = st.form_submit_button("Confirm & Explain Results", type="primary")

        if submitted:
            if age_band == "Select..." or sex == "Select..." or pregnant == "Select...":
                st.error("Please select your age band, sex, and pregnancy status (or choose 'Prefer not to say').")
            elif pregnant in ("Yes", "Unsure"):
                st.warning(
                    "Pregnancy reference ranges and targets differ from standard adult ranges. "
                    "We cannot classify these values here—please ask your doctor to interpret your report."
                )
            else:
                items: list[LabInputItem] = []
                missing_val = False
                if use_fpg and "Fasting plasma glucose" in test_by_name:
                    if fpg_val is None:
                        missing_val = True
                    else:
                        items.append(
                            LabInputItem(
                                test_id=test_by_name["Fasting plasma glucose"].test_id,
                                value=fpg_val,
                                unit=fpg_unit,
                                lab_range_low=fpg_lab_low,
                                lab_range_high=fpg_lab_high,
                            )
                        )
                if use_hba1c and "HbA1c" in test_by_name:
                    if hba1c_val is None:
                        missing_val = True
                    else:
                        items.append(
                            LabInputItem(
                                test_id=test_by_name["HbA1c"].test_id,
                                value=hba1c_val,
                                unit=hba1c_unit,
                                lab_range_low=hba1c_lab_low,
                                lab_range_high=hba1c_lab_high,
                            )
                        )
                if use_ogtt and "2-hour post-load glucose (OGTT)" in test_by_name:
                    if ogtt_val is None:
                        missing_val = True
                    else:
                        items.append(
                            LabInputItem(
                                test_id=test_by_name["2-hour post-load glucose (OGTT)"].test_id,
                                value=ogtt_val,
                                unit=ogtt_unit,
                                lab_range_low=ogtt_lab_low,
                                lab_range_high=ogtt_lab_high,
                            )
                        )

                if missing_val:
                    st.error("Please enter a value for each selected test.")
                elif not items:
                    st.error("Please select at least one test.")
                else:
                    normalized_sex = "any" if sex == "Prefer not to say" else sex
                    try:
                        with st.spinner("Evaluating rules and generating verified explanation..."):
                            with SessionLocal() as session:
                                output = run_explanation_pipeline(
                                    session,
                                    items,
                                    language=language,
                                    age_band=age_band,
                                    sex=normalized_sex,
                                    data_origin="synthetic",
                                    anon_user_id=anon_user_id.strip() or None,
                                    report_date=date.today(),
                                )

                        st.subheader("Rule Engine Findings")
                        for f in output.findings:
                            color = FLAG_COLORS.get(f.flag or "unknown", "#6c757d")
                            st.markdown(
                                f"<div style='padding:10px;border-left:6px solid {color};background:#f8f9fa;color:#1a1a1a;border-radius:4px;margin-bottom:8px;'>"
                                f"<strong>{f.test.name}</strong>: <code style='color:#1a1a1a;background:#e9ecef;padding:2px 4px;border-radius:3px;'>{float(f.value_normalized):g} {f.test.canonical_unit}</code> "
                                f"| Flag: <strong style='color:{color};'>{(f.flag or 'unknown').upper()}</strong> "
                                f"| Category: <em>{f.category_label}</em>"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                            if f.used_lab_range and f.lab_range_flag and f.lab_range_flag != f.flag:
                                st.info(
                                    f"Note for **{f.test.name}**: Guideline rule flagged **{f.flag}**, "
                                    f"while your lab-printed range flagged **{f.lab_range_flag}**. Ask your doctor which target applies to you."
                                )
                            if f.is_urgent:
                                st.error(f"Urgent notice for **{f.test.name}**: Please contact a doctor promptly.")

                        if output.explanation.provider == "template":
                            st.subheader("Basic Explanation (AI unavailable)")
                        else:
                            st.subheader(f"Verified Explanation ({output.explanation.language})")
                        st.caption(
                            f"Provider: `{output.explanation.provider}` | Model: `{output.explanation.model_name}` | "
                            f"Status: `{output.verification.final_status}` (attempts: {output.verification.attempts})"
                        )

                        sections = output.sections
                        _headings = {
                            "hindi": ("सारांश", "प्रत्येक जांच", "डॉक्टर से पूछने योग्य प्रश्न", "तुरंत सहायता कब लें"),
                            "marathi": ("सारांश", "प्रत्येक तपासणी", "डॉक्टरांना विचारण्याचे प्रश्न", "तातडीची मदत कधी घ्यावी"),
                        }.get(
                            language.strip().lower(),
                            ("Summary", "Each Test", "Questions to Ask Your Doctor", "When to Seek Urgent Help"),
                        )
                        st.markdown(f"#### {_headings[0]}")
                        st.write(sections.get("SUMMARY", ""))
                        st.markdown(f"#### {_headings[1]}")
                        st.write(sections.get("EACH_TEST", ""))
                        st.markdown(f"#### {_headings[2]}")
                        st.write(sections.get("QUESTIONS_FOR_DOCTOR", ""))
                        st.markdown(f"#### {_headings[3]}")
                        st.write(sections.get("WHEN_TO_SEEK_URGENT_HELP", ""))
                    except UnknownUnitError as exc:
                        st.error(str(exc))

    with tab_xray:
        st.subheader("Chest X-ray Photograph Analysis (Research Prototype)")
        st.info(
            "**Module 2 (V3 Research Prototype):** Checks only 3 findings "
            "(`cardiomegaly`, `pleural effusion`, `consolidation`) on phone photos of frontal adult chest X-rays. "
            "It **never** diagnoses, never says an X-ray is \"normal\", and **never** sends uploaded images to external LLM APIs."
        )

        consent_ok = st.checkbox(
            "I confirm this is a research test (or consented photo) and I have removed/cropped any patient name, ID, or hospital label.",
            value=False,
        )
        xray_lang = st.selectbox(
            "X-ray Explanation Language",
            ["English", "Hindi", "Marathi"],
            key="xray_lang",
        )
        uploaded_xray = st.file_uploader(
            "Upload frontal chest X-ray film photo (PNG/JPG)",
            type=["png", "jpg", "jpeg"],
            key="xray_uploader",
        )

        if uploaded_xray is not None:
            from PIL import Image
            from ml.quality_gate import check_xray_quality
            from core.xray_explainer import FIXED_SAFETY_LINE

            raw_img = Image.open(uploaded_xray).convert("RGB")
            w, h = raw_img.size
            st.markdown("#### Crop Out Name / Header Area")
            c1, c2, c3, c4 = st.columns(4)
            crop_top = c1.slider("Crop top %", 0, 40, 10, key="crop_top")
            crop_bottom = c2.slider("Crop bottom %", 0, 40, 0, key="crop_bottom")
            crop_left = c3.slider("Crop left %", 0, 40, 0, key="crop_left")
            crop_right = c4.slider("Crop right %", 0, 40, 0, key="crop_right")

            left_px = int(w * crop_left / 100)
            top_px = int(h * crop_top / 100)
            right_px = max(left_px + 1, int(w * (100 - crop_right) / 100))
            bottom_px = max(top_px + 1, int(h * (100 - crop_bottom) / 100))
            cropped = raw_img.crop((left_px, top_px, right_px, bottom_px))
            st.image(cropped, caption="Cropped preview (not saved to disk or sent to LLM)", width=360)

            if not consent_ok:
                st.warning("Please confirm the consent & name-removal checkbox above before checking the image.")
            elif st.button("Run Quality Gate & Check Model"):
                q_res = check_xray_quality(cropped)
                if not q_res.accepted:
                    st.error(f"**Retake requested (`{q_res.status}`):** {q_res.message}")
                    st.caption(
                        f"Blur score: `{q_res.blur_score}` | Brightness: `{q_res.mean_brightness}` | "
                        f"Colorfulness: `{q_res.colorfulness}`"
                    )
                else:
                    st.success("Image passed basic blur, exposure, and X-ray color checks.")
                    ckpt_path = os.getenv(
                        "XRAY_CHECKPOINT_PATH",
                        "checkpoints/densenet121_robust_ignore_best.pt",
                    )
                    if not os.path.exists(ckpt_path):
                        st.warning(
                            f"Trained model checkpoint not found at `{ckpt_path}`. "
                            "Train the DenseNet-121 baseline and robust models in **Google Colab** using "
                            "`notebooks/colab_train_v3.md` / `ml/train.py`, then place the frozen checkpoint there."
                        )
                    else:
                        st.info(
                            f"Checkpoint detected at `{ckpt_path}`. Connect `core.xray_pipeline.process_xray_study` "
                            "with your frozen validation temperature & thresholds to run inference and Grad-CAM."
                        )
                st.caption(f"**Safety Note:** {FIXED_SAFETY_LINE}")

    with tab_trends:
        st.subheader("Saved Test Trends")
        lookup_id = st.text_input("Enter Anonymous ID to view trends", value="")
        if lookup_id.strip():
            with SessionLocal() as session:
                rows = session.execute(
                    select(Report.report_date, TestCatalog.name, Finding.value_normalized, TestCatalog.canonical_unit)
                    .join(Finding, Finding.report_id == Report.report_id)
                    .join(TestCatalog, TestCatalog.test_id == Finding.test_id)
                    .where(Report.anon_user_id == lookup_id.strip())
                    .order_by(Report.report_date.asc(), Report.report_id.asc())
                ).all()
            if not rows:
                st.info("No saved reports found for this Anonymous ID.")
            else:
                df = pd.DataFrame(rows, columns=["Date", "Test", "Value", "Unit"])
                df["Value"] = df["Value"].astype(float)
                st.dataframe(df, use_container_width=True)
                for test_name, group in df.groupby("Test"):
                    st.markdown(f"**{test_name} ({group['Unit'].iloc[0]})**")
                    st.line_chart(group.set_index("Date")["Value"])


if __name__ == "__main__":
    main()
