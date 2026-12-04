-- Placeholder Liver Function Test (LFT) rules (status = 'draft').
-- Conservative range-based wording; must be verified against clinical guidelines and reviewed by a clinician.

INSERT INTO test_catalog (name, loinc_code, canonical_unit, panel, plain_meaning_en) VALUES
  ('SGPT (ALT)', '1742-6', 'U/L', 'liver', 'A liver enzyme that can rise when liver cells are stressed or irritated.'),
  ('SGOT (AST)', '1920-8', 'U/L', 'liver', 'An enzyme found in the liver and muscles.'),
  ('ALP', '6768-6', 'U/L', 'liver', 'An enzyme related to the liver, bile ducts, and bones.'),
  ('GGT', '2324-2', 'U/L', 'liver', 'An enzyme related to the liver and bile ducts.'),
  ('Total Bilirubin', '1975-2', 'mg/dL', 'liver', 'A yellow pigment processed by the liver.')
ON CONFLICT (name) DO NOTHING;

INSERT INTO rule_source (guideline_name, year, publisher, page_or_url)
VALUES ('Standard Adult LFT Reference Ranges (Placeholder - Verify with Lab & Clinician)', 2025, 'Placeholder', '');

-- SGPT (ALT) U/L
INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 0, 56, 'normal', 'typical adult reference range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'SGPT (ALT)' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 56, 9999, 'high', 'above typical adult reference range (discuss with doctor)', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'SGPT (ALT)' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

-- SGOT (AST) U/L
INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 0, 40, 'normal', 'typical adult reference range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'SGOT (AST)' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 40, 9999, 'high', 'above typical adult reference range (discuss with doctor)', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'SGOT (AST)' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

-- ALP U/L
INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 0, 44, 'low', 'below typical adult reference range (discuss with doctor)', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'ALP' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 44, 147, 'normal', 'typical adult reference range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'ALP' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 147, 9999, 'high', 'above typical adult reference range (discuss with doctor)', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'ALP' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

-- GGT U/L
INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 0, 60, 'normal', 'typical adult reference range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'GGT' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 60, 9999, 'high', 'above typical adult reference range (discuss with doctor)', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'GGT' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

-- Total Bilirubin mg/dL
INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 0, 1.2, 'normal', 'typical adult reference range', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'Total Bilirubin' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;

INSERT INTO rule (test_id, rule_type, sex, age_min, age_max, low_bound, high_bound, flag, category_label, is_urgent, source_id, status)
SELECT t.test_id, 'range', 'any', 18, 120, 1.2, 9999, 'high', 'above typical adult reference range (discuss with doctor)', FALSE, s.source_id, 'draft'
FROM test_catalog t, rule_source s WHERE t.name = 'Total Bilirubin' AND s.guideline_name LIKE 'Standard Adult LFT%' LIMIT 1;
