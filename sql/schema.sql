-- Rule-Grounded Multilingual Lab Report Explanation
-- PostgreSQL Schema (Supabase-compatible) — Section 5.1 & 5.2

CREATE TABLE IF NOT EXISTS test_catalog (
  test_id SERIAL PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  loinc_code TEXT,
  canonical_unit TEXT NOT NULL,
  panel TEXT NOT NULL,
  plain_meaning_en TEXT
);

CREATE TABLE IF NOT EXISTS unit_conversion (
  conversion_id SERIAL PRIMARY KEY,
  test_id INT REFERENCES test_catalog(test_id),
  from_unit TEXT NOT NULL,
  to_unit TEXT NOT NULL,
  factor NUMERIC NOT NULL,
  UNIQUE (test_id, from_unit, to_unit)
);

CREATE TABLE IF NOT EXISTS rule_source (
  source_id SERIAL PRIMARY KEY,
  guideline_name TEXT NOT NULL,
  year INT,
  publisher TEXT,
  page_or_url TEXT
);

CREATE TABLE IF NOT EXISTS rule (
  rule_id SERIAL PRIMARY KEY,
  test_id INT REFERENCES test_catalog(test_id),
  rule_type TEXT CHECK (rule_type IN ('range', 'category')),
  sex TEXT DEFAULT 'any',
  age_min INT DEFAULT 0,
  age_max INT DEFAULT 120,
  low_bound NUMERIC,
  high_bound NUMERIC,            -- low inclusive, high exclusive
  flag TEXT NOT NULL,            -- low | normal | high | very_high
  category_label TEXT,
  is_urgent BOOLEAN DEFAULT FALSE,
  urgent_message_key TEXT,
  source_id INT REFERENCES rule_source(source_id),
  status TEXT DEFAULT 'draft',   -- draft | reviewed
  reviewer TEXT,
  reviewed_on DATE,
  version INT DEFAULT 1
);

CREATE TABLE IF NOT EXISTS report (
  report_id SERIAL PRIMARY KEY,
  anon_user_id TEXT,
  report_date DATE,
  age_band TEXT,
  sex TEXT,
  data_origin TEXT CHECK (data_origin IN ('synthetic', 'consented', 'public')),
  created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS report_value (
  value_id SERIAL PRIMARY KEY,
  report_id INT REFERENCES report(report_id),
  test_id INT REFERENCES test_catalog(test_id),
  value NUMERIC NOT NULL,
  unit TEXT NOT NULL,
  lab_range_low NUMERIC,
  lab_range_high NUMERIC
);

CREATE TABLE IF NOT EXISTS finding (
  finding_id SERIAL PRIMARY KEY,
  report_id INT REFERENCES report(report_id),
  test_id INT REFERENCES test_catalog(test_id),
  value_normalized NUMERIC,
  flag TEXT,
  category_label TEXT,
  rule_id_used INT REFERENCES rule(rule_id),
  used_lab_range BOOLEAN DEFAULT FALSE,
  lab_range_flag TEXT,
  is_urgent BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS explanation (
  explanation_id SERIAL PRIMARY KEY,
  report_id INT REFERENCES report(report_id),
  language TEXT NOT NULL,
  provider TEXT,
  model_name TEXT,
  prompt_version TEXT,
  text_body TEXT NOT NULL,
  questions_for_doctor TEXT,
  created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS verification (
  verification_id SERIAL PRIMARY KEY,
  explanation_id INT REFERENCES explanation(explanation_id),
  numbers_ok BOOLEAN NOT NULL,
  flags_ok BOOLEAN NOT NULL,
  banned_claim_found BOOLEAN NOT NULL,
  headers_ok BOOLEAN NOT NULL DEFAULT TRUE,
  attempts INT NOT NULL DEFAULT 1,
  final_status TEXT CHECK (final_status IN ('pass', 'fallback_template'))
);

CREATE TABLE IF NOT EXISTS llm_config (
  config_id SERIAL PRIMARY KEY,
  provider TEXT NOT NULL,
  model_name TEXT NOT NULL,
  priority INT NOT NULL,
  enabled BOOLEAN DEFAULT TRUE,
  notes TEXT
);

CREATE TABLE IF NOT EXISTS verifier_lexicon (
  lexicon_id SERIAL PRIMARY KEY,
  language TEXT NOT NULL,
  entry_type TEXT CHECK (entry_type IN ('flag_low', 'flag_normal', 'flag_high', 'flag_very_high', 'uncertainty', 'negation', 'banned_claim')),
  phrase TEXT NOT NULL
);

-- Version 3: Module 2 (Chest X-ray photograph) tables
CREATE TABLE IF NOT EXISTS xray_study (
  study_id SERIAL PRIMARY KEY,
  report_id INT REFERENCES report(report_id),
  quality_status TEXT NOT NULL CHECK (quality_status IN ('accepted', 'rejected_blur', 'rejected_exposure', 'rejected_not_cxr')),
  data_origin TEXT CHECK (data_origin IN ('synthetic', 'consented', 'public')),
  created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS model_version (
  model_id SERIAL PRIMARY KEY,
  architecture TEXT NOT NULL,
  data_used TEXT NOT NULL,
  thresholds TEXT,
  temperature NUMERIC(8, 4) DEFAULT 1.0,
  created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS image_finding (
  image_finding_id SERIAL PRIMARY KEY,
  study_id INT REFERENCES xray_study(study_id),
  model_id INT REFERENCES model_version(model_id),
  finding_name TEXT NOT NULL CHECK (finding_name IN ('cardiomegaly', 'pleural effusion', 'consolidation')),
  probability NUMERIC(8, 6),
  decision TEXT NOT NULL CHECK (decision IN ('flag', 'not_flagged', 'uncertain'))
);

CREATE TABLE IF NOT EXISTS eval_item (
  item_id SERIAL PRIMARY KEY,
  test_id INT REFERENCES test_catalog(test_id),
  input_value NUMERIC NOT NULL,
  unit TEXT NOT NULL,
  sex TEXT DEFAULT 'any',
  age INT DEFAULT 35,
  expected_flag TEXT NOT NULL,
  reviewed_by TEXT
);

CREATE TABLE IF NOT EXISTS eval_result (
  result_id SERIAL PRIMARY KEY,
  run_id TEXT NOT NULL,
  item_id INT REFERENCES eval_item(item_id),
  system_variant TEXT CHECK (system_variant IN ('raw_llm', 'rule_grounded', 'template')),
  metric TEXT NOT NULL,
  score NUMERIC NOT NULL
);

CREATE TABLE IF NOT EXISTS rating (
  rating_id SERIAL PRIMARY KEY,
  explanation_id INT REFERENCES explanation(explanation_id),
  rater_type TEXT CHECK (rater_type IN ('native', 'clinician', 'user')),
  clarity INT CHECK (clarity BETWEEN 1 AND 5),
  correctness INT CHECK (correctness BETWEEN 1 AND 5),
  tone INT CHECK (tone BETWEEN 1 AND 5),
  comment TEXT
);
