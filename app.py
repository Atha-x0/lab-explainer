"""Streamlit web app for Rule-Grounded Multilingual Lab Report Explanation (Section 9)."""

import os
from datetime import date

import pandas as pd
import streamlit as st
from sqlalchemy import select

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.models import Finding, Report, TestCatalog
from core.ocr import OCRUnavailableError, extract_text_from_file, parse_lab_values_from_text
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

    tab_explain, tab_trends = st.tabs(["Explain Lab Report", "Trends"])

    with tab_explain:
        col_meta1, col_meta2, col_meta3, col_meta4 = st.columns(4)
        with col_meta1:
            language = st.selectbox("Explanation Language", ["English", "Hindi", "Marathi"])
        with col_meta2:
            age_band = st.selectbox("Age Band", ["18-29", "30-39", "40-49", "50-59", "60+"])
        with col_meta3:
            sex = st.selectbox("Sex", ["any", "M", "F"])
        with col_meta4:
            anon_user_id = st.text_input(
                "Anonymous ID (optional, for Trends)", value="", placeholder="e.g. demo-user-1"
            )

        input_mode = st.radio(
            "How would you like to enter your report?",
            ["Manual Add", "Photo / PDF Import (Local OCR + Confirm)"],
            horizontal=True,
        )

        # Initialize prefill state for the confirm-values form
        if "prefill" not in st.session_state:
            st.session_state.prefill = {
                "use_fpg": True,
                "fpg_val": 95.0,
                "fpg_unit": "mg/dL",
                "fpg_low": 0.0,
                "fpg_high": 0.0,
                "use_hba1c": True,
                "hba1c_val": 5.4,
                "hba1c_unit": "%",
                "hba1c_low": 0.0,
                "hba1c_high": 0.0,
                "use_ogtt": False,
                "ogtt_val": 130.0,
                "ogtt_unit": "mg/dL",
                "ogtt_low": 0.0,
                "ogtt_high": 0.0,
            }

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
                "OCR runs **100% locally** on your machine. Your photo/PDF and personal details are **never** sent to any LLM. "
                "On mobile, tap **Browse files** to take a photo directly with your camera or pick a PDF."
            )
            uploaded = st.file_uploader(
                "Upload Lab Report (JPG, PNG, or PDF)",
                type=["png", "jpg", "jpeg", "pdf"],
            )
            if uploaded is not None and st.button("Scan Report with Local OCR"):
                try:
                    with st.spinner("Scanning report locally..."):
                        raw_text = extract_text_from_file(uploaded.getvalue(), uploaded.name)
                        candidates = parse_lab_values_from_text(raw_text)
                    with st.expander("Raw OCR Text (Local Only — Not Sent to LLM)"):
                        st.text(raw_text or "(No text detected)")
                    if not candidates:
                        st.warning(
                            "Could not auto-detect glucose or HbA1c lines. Please enter or adjust the values below."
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
                                    "fpg_low": float(c.lab_range_low or 0.0),
                                    "fpg_high": float(c.lab_range_high or 0.0),
                                }
                            )
                        if "HbA1c" in by_name:
                            c = by_name["HbA1c"]
                            st.session_state.prefill.update(
                                {
                                    "use_hba1c": True,
                                    "hba1c_val": float(c.value),
                                    "hba1c_unit": "%",
                                    "hba1c_low": float(c.lab_range_low or 0.0),
                                    "hba1c_high": float(c.lab_range_high or 0.0),
                                }
                            )
                        if "2-hour post-load glucose (OGTT)" in by_name:
                            c = by_name["2-hour post-load glucose (OGTT)"]
                            st.session_state.prefill.update(
                                {
                                    "use_ogtt": True,
                                    "ogtt_val": float(c.value),
                                    "ogtt_unit": c.unit if c.unit in ("mg/dL", "mmol/L") else "mg/dL",
                                    "ogtt_low": float(c.lab_range_low or 0.0),
                                    "ogtt_high": float(c.lab_range_high or 0.0),
                                }
                            )
                        st.success(
                            f"Detected {len(candidates)} test(s). Please **confirm or edit** the values below before explaining."
                        )
                except OCRUnavailableError as exc:
                    st.error(str(exc))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not read file: {exc}")

        pf = st.session_state.prefill
        st.subheader("Confirm Lab Values")
        with st.form("lab_values_form"):
            c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
            with c1:
                use_fpg = st.checkbox("Fasting plasma glucose", value=pf["use_fpg"])
            with c2:
                fpg_val = st.number_input("FPG Value", min_value=0.0, max_value=2000.0, value=pf["fpg_val"], step=1.0)
            with c3:
                fpg_unit = st.selectbox(
                    "FPG Unit", ["mg/dL", "mmol/L"], index=0 if pf["fpg_unit"] == "mg/dL" else 1, key="fpg_unit"
                )
            with c4:
                fpg_lab_low = st.number_input("Lab Low (opt)", min_value=0.0, value=pf["fpg_low"], key="fpg_low")
            with c5:
                fpg_lab_high = st.number_input("Lab High (opt)", min_value=0.0, value=pf["fpg_high"], key="fpg_high")

            c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
            with c1:
                use_hba1c = st.checkbox("HbA1c", value=pf["use_hba1c"])
            with c2:
                hba1c_val = st.number_input(
                    "HbA1c Value", min_value=0.0, max_value=30.0, value=pf["hba1c_val"], step=0.1
                )
            with c3:
                hba1c_unit = st.selectbox("HbA1c Unit", ["%"], key="hba1c_unit")
            with c4:
                hba1c_lab_low = st.number_input("Lab Low (opt)", min_value=0.0, value=pf["hba1c_low"], key="hba1c_low")
            with c5:
                hba1c_lab_high = st.number_input("Lab High (opt)", min_value=0.0, value=pf["hba1c_high"], key="hba1c_high")

            c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 2])
            with c1:
                use_ogtt = st.checkbox("2-hour post-load glucose (OGTT)", value=pf["use_ogtt"])
            with c2:
                ogtt_val = st.number_input(
                    "OGTT Value", min_value=0.0, max_value=2000.0, value=pf["ogtt_val"], step=1.0
                )
            with c3:
                ogtt_unit = st.selectbox(
                    "OGTT Unit", ["mg/dL", "mmol/L"], index=0 if pf["ogtt_unit"] == "mg/dL" else 1, key="ogtt_unit"
                )
            with c4:
                ogtt_lab_low = st.number_input("Lab Low (opt)", min_value=0.0, value=pf["ogtt_low"], key="ogtt_low")
            with c5:
                ogtt_lab_high = st.number_input("Lab High (opt)", min_value=0.0, value=pf["ogtt_high"], key="ogtt_high")

            submitted = st.form_submit_button("Confirm & Explain Results", type="primary")

        if submitted:
            items: list[LabInputItem] = []
            if use_fpg and "Fasting plasma glucose" in test_by_name:
                items.append(
                    LabInputItem(
                        test_id=test_by_name["Fasting plasma glucose"].test_id,
                        value=fpg_val,
                        unit=fpg_unit,
                        lab_range_low=fpg_lab_low if fpg_lab_low > 0 else None,
                        lab_range_high=fpg_lab_high if fpg_lab_high > 0 else None,
                    )
                )
            if use_hba1c and "HbA1c" in test_by_name:
                items.append(
                    LabInputItem(
                        test_id=test_by_name["HbA1c"].test_id,
                        value=hba1c_val,
                        unit=hba1c_unit,
                        lab_range_low=hba1c_lab_low if hba1c_lab_low > 0 else None,
                        lab_range_high=hba1c_lab_high if hba1c_lab_high > 0 else None,
                    )
                )
            if use_ogtt and "2-hour post-load glucose (OGTT)" in test_by_name:
                items.append(
                    LabInputItem(
                        test_id=test_by_name["2-hour post-load glucose (OGTT)"].test_id,
                        value=ogtt_val,
                        unit=ogtt_unit,
                        lab_range_low=ogtt_lab_low if ogtt_lab_low > 0 else None,
                        lab_range_high=ogtt_lab_high if ogtt_lab_high > 0 else None,
                    )
                )

            if not items:
                st.error("Please select at least one test.")
            else:
                try:
                    with st.spinner("Evaluating rules and generating verified explanation..."):
                        with SessionLocal() as session:
                            output = run_explanation_pipeline(
                                session,
                                items,
                                language=language,
                                age_band=age_band,
                                sex=sex,
                                data_origin="synthetic",
                                anon_user_id=anon_user_id.strip() or None,
                                report_date=date.today(),
                            )

                    st.subheader("Rule Engine Findings")
                    for f in output.findings:
                        color = FLAG_COLORS.get(f.flag or "unknown", "#6c757d")
                        st.markdown(
                            f"<div style='padding:10px;border-left:6px solid {color};background:#f8f9fa;margin-bottom:8px;'>"
                            f"<strong>{f.test.name}</strong>: <code>{float(f.value_normalized):g} {f.test.canonical_unit}</code> "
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

                    st.subheader(f"Verified Explanation ({output.explanation.language})")
                    st.caption(
                        f"Provider: `{output.explanation.provider}` | Model: `{output.explanation.model_name}` | "
                        f"Status: `{output.verification.final_status}` (attempts: {output.verification.attempts})"
                    )

                    sections = output.sections
                    st.markdown("#### Summary")
                    st.write(sections.get("SUMMARY", ""))
                    st.markdown("#### Each Test")
                    st.write(sections.get("EACH_TEST", ""))
                    st.markdown("#### Questions to Ask Your Doctor")
                    st.write(sections.get("QUESTIONS_FOR_DOCTOR", ""))
                    st.markdown("#### When to Seek Urgent Help")
                    st.write(sections.get("WHEN_TO_SEEK_URGENT_HELP", ""))
                except UnknownUnitError as exc:
                    st.error(str(exc))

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
