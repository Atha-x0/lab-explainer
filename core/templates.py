"""Safe deterministic fallback templates in English, Hindi, and Marathi (Section 7.1 & 7.4)."""

from typing import Sequence

from core.models import Finding


def _fmt(val: float) -> str:
    num = float(val)
    return str(int(num)) if num.is_integer() else f"{num:g}"


_FLAG_LABELS = {
    "hindi": {"normal": "सामान्य", "low": "कम", "high": "अधिक", "very_high": "बहुत अधिक", "unknown": "अज्ञात"},
    "marathi": {"normal": "सामान्य", "low": "कमी", "high": "जास्त", "very_high": "खूप जास्त", "unknown": "अज्ञात"},
}

_CATEGORY_LABELS = {
    "hindi": {
        "Normal": "सामान्य",
        "Low": "कम",
        "High": "अधिक",
        "Very High": "बहुत अधिक",
        "Borderline": "सीमा रेखा",
        "Prediabetes": "प्रीडायबिटीज",
        "Diabetes": "डायबिटीज",
        "Hypoglycemia": "हाइपोग्लाइसीमिया (कम शुगर)",
        "Hyperglycemia": "हाइपरग्लाइसीमिया (अधिक शुगर)",
        "Elevated": "बढ़ा हुआ",
    },
    "marathi": {
        "Normal": "सामान्य",
        "Low": "कमी",
        "High": "जास्त",
        "Very High": "खूप जास्त",
        "Borderline": "सीमारेषा",
        "Prediabetes": "प्रीडायबिटीज",
        "Diabetes": "डायबिटीज",
        "Hypoglycemia": "हायपोग्लायसेमिया (कमी साखर)",
        "Hyperglycemia": "हायपरग्लायसेमिया (जास्त साखर)",
        "Elevated": "वाढलेले",
    },
}


def build_safe_template(findings: Sequence[Finding], language: str = "English") -> str:
    """Build a verified, non-diagnostic fallback explanation from Finding rows."""
    lang = language.strip().lower()

    if lang == "hindi":
        summary = "यह आपकी लैब रिपोर्ट के मानों का एक सरल सारांश है। यह चिकित्सीय निदान नहीं है।"
        each_lines = []
        for f in findings:
            val = _fmt(float(f.value_normalized)) if f.value_normalized is not None else "unknown"
            flag_label = _FLAG_LABELS["hindi"].get(f.flag or "unknown", f.flag or "unknown")
            cat_label = _CATEGORY_LABELS["hindi"].get(f.category_label or "", f.category_label or "")
            each_lines.append(
                f"- {f.test.name}: {val} {f.test.canonical_unit} (श्रेणी: {cat_label}, स्थिति: {flag_label})."
            )
        questions = (
            "- मेरे इन परिणामों का मेरे स्वास्थ्य के संदर्भ में क्या अर्थ है?\n"
            "- क्या मुझे यह जांच दोहराने या किसी अन्य जांच की आवश्यकता है?"
        )
        urgent = "यदि आपको चक्कर आना, अत्यधिक कमजोरी या गंभीर लक्षण महसूस हों, तो तुरंत डॉक्टर से संपर्क करें।"
        return (
            f"SUMMARY:\n{summary}\n\n"
            f"EACH_TEST:\n" + "\n".join(each_lines) + "\n\n"
            f"QUESTIONS_FOR_DOCTOR:\n{questions}\n\n"
            f"WHEN_TO_SEEK_URGENT_HELP:\n{urgent}"
        )
    elif lang == "marathi":
        summary = "हा तुमच्या लॅब रिपोर्टमधील मूल्यांचा साधा सारांश आहे. हे वैद्यकीय निदान नाही."
        each_lines = []
        for f in findings:
            val = _fmt(float(f.value_normalized)) if f.value_normalized is not None else "unknown"
            flag_label = _FLAG_LABELS["marathi"].get(f.flag or "unknown", f.flag or "unknown")
            cat_label = _CATEGORY_LABELS["marathi"].get(f.category_label or "", f.category_label or "")
            each_lines.append(
                f"- {f.test.name}: {val} {f.test.canonical_unit} (वर्ग: {cat_label}, स्थिती: {flag_label})."
            )
        questions = (
            "- माझ्या आरोग्याच्या संदर्भात या निकालांचा अर्थ काय आहे?\n"
            "- मला ही तपासणी पुन्हा करण्याची किंवा इतर तपासण्यांची गरज आहे का?"
        )
        urgent = "चक्कर येणे, तीव्र अशक्तपणा किंवा गंभीर लक्षणे जाणवल्यास त्वरित डॉक्टरांशी संपर्क साधा."
        return (
            f"SUMMARY:\n{summary}\n\n"
            f"EACH_TEST:\n" + "\n".join(each_lines) + "\n\n"
            f"QUESTIONS_FOR_DOCTOR:\n{questions}\n\n"
            f"WHEN_TO_SEEK_URGENT_HELP:\n{urgent}"
        )
    else:
        summary = (
            "Here is a simple summary of your lab values based on reference bands. "
            "This is not a medical diagnosis; please discuss your full report with your doctor."
        )
        each_lines = []
        for f in findings:
            val = _fmt(float(f.value_normalized)) if f.value_normalized is not None else "unknown"
            meaning = f" {f.test.plain_meaning_en}" if getattr(f.test, "plain_meaning_en", None) else ""
            if f.flag == "normal":
                status_text = "Your value is in the normal range."
            else:
                status_text = f"flag: {f.flag}, in the range that doctors associate with {f.category_label}."
            line = f"- {f.test.name}: {val} {f.test.canonical_unit} ({status_text}){meaning}"
            each_lines.append(line)
        questions = (
            "- What do these values mean for me considering my medical history?\n"
            "- Do I need to repeat any of these tests or take follow-up tests?"
        )
        urgent = "Contact a doctor promptly if any value is marked urgent or if you feel unwell."

    return (
        f"SUMMARY:\n{summary}\n\n"
        f"EACH_TEST:\n" + "\n".join(each_lines) + "\n\n"
        f"QUESTIONS_FOR_DOCTOR:\n{questions}\n\n"
        f"WHEN_TO_SEEK_URGENT_HELP:\n{urgent}"
    )
