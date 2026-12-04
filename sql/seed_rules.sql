-- Placeholder seed rules (status = 'draft').
-- Must be verified against current ADA Standards of Care and reviewed by a clinician.

INSERT INTO test_catalog (name, loinc_code, canonical_unit, panel, plain_meaning_en) VALUES
  ('Fasting plasma glucose', '1558-6', 'mg/dL', 'glucose', 'Blood sugar level after fasting for at least 8 hours.'),
  ('2-hour post-load glucose (OGTT)', '1521-4', 'mg/dL', 'glucose', 'Blood sugar level 2 hours after a glucose drink.'),
  ('HbA1c', '4548-4', '%', 'glucose', 'Average blood sugar over roughly the past 2 to 3 months.')
ON CONFLICT (name) DO NOTHING;

-- Unit conversions (mg/dL <-> mmol/L for glucose: 1 mmol/L = 18.0182 mg/dL)
INSERT INTO unit_conversion (test_id, from_unit, to_unit, factor)
SELECT test_id, 'mmol/L', 'mg/dL', 18.0182 FROM test_catalog WHERE name = 'Fasting plasma glucose'
ON CONFLICT DO NOTHING;

INSERT INTO unit_conversion (test_id, from_unit, to_unit, factor)
SELECT test_id, 'mg/dL', 'mmol/L', 0.055499 FROM test_catalog WHERE name = 'Fasting plasma glucose'
ON CONFLICT DO NOTHING;

INSERT INTO unit_conversion (test_id, from_unit, to_unit, factor)
SELECT test_id, 'mmol/L', 'mg/dL', 18.0182 FROM test_catalog WHERE name = '2-hour post-load glucose (OGTT)'
ON CONFLICT DO NOTHING;

INSERT INTO unit_conversion (test_id, from_unit, to_unit, factor)
SELECT test_id, 'mg/dL', 'mmol/L', 0.055499 FROM test_catalog WHERE name = '2-hour post-load glucose (OGTT)'
ON CONFLICT DO NOTHING;

-- Placeholder guideline source (to be verified)
INSERT INTO rule_source (guideline_name, year, publisher, page_or_url)
VALUES ('ADA Standards of Care in Diabetes (Placeholder - Verify)', 2025, 'American Diabetes Association', 'https://diabetesjournals.org/care');

-- Seed rules (status = 'draft', low_bound inclusive, high_bound exclusive)
-- Fasting plasma glucose (mg/dL)
INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'category', 'any', 0, 120, 0, 100, 'normal', 'normal range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'Fasting plasma glucose' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'category', 'any', 0, 120, 100, 126, 'high', 'prediabetes range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'Fasting plasma glucose' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'category', 'any', 0, 120, 126, 9999, 'high', 'diabetes range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'Fasting plasma glucose' LIMIT 1;

-- 2-hour post-load glucose (OGTT) (mg/dL)
INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'category', 'any', 0, 120, 0, 140, 'normal', 'normal range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = '2-hour post-load glucose (OGTT)' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'category', 'any', 0, 120, 140, 200, 'high', 'prediabetes range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = '2-hour post-load glucose (OGTT)' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'category', 'any', 0, 120, 200, 9999, 'high', 'diabetes range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = '2-hour post-load glucose (OGTT)' LIMIT 1;

-- HbA1c (%)
INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'category', 'any', 0, 120, 0, 5.7, 'normal', 'normal range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'HbA1c' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'category', 'any', 0, 120, 5.7, 6.5, 'high', 'prediabetes range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'HbA1c' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'category', 'any', 0, 120, 6.5, 100, 'high', 'diabetes range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'HbA1c' LIMIT 1;

-- Default LLM fallback configuration (verify current free-tier model names)
INSERT INTO llm_config (provider, model_name, priority, enabled, notes) VALUES
  ('gemini', 'gemini-2.5-flash', 1, TRUE, 'Primary free tier via Google AI Studio'),
  ('groq', 'llama-3.3-70b-versatile', 2, TRUE, 'Fast open-model fallback on Groq free tier'),
  ('openrouter', 'meta-llama/llama-3.3-70b-instruct:free', 3, TRUE, 'Extra free-tier redundancy'),
  ('ollama', 'qwen2.5:7b-instruct', 4, FALSE, 'Private local option for consented data');
