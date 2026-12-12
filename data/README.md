# Evaluation data

Files marked *fetched* are not in this repository; `python3 scripts/fetch_data.py` downloads them and checks
each against the SHA-256 of the copy used in the paper.

## housing/: tenant-law benchmark (created by the authors)

- `sources.csv`: one row per document: file, title, publisher, edition, state, pages, bytes, SHA-256,
  source address and its status (whether the copy at that address was checked to be byte-identical).
  Two pairs are editions of the same guide (TestPDF_1/10, Michigan; TestPDF_6/8, New York), so the 20 files
  are 18 distinct publications.
- `pdfs/TestPDF_1.pdf … TestPDF_20.pdf` (*fetched*): public tenant guides, handbooks and legislative texts
  covering 17 US states (1979–2026). They belong to their publishers and are not redistributed.
- `questions_test.txt`: the frozen test set, 263 questions over 20 documents (195 answerable, 68 unanswerable).
  Format: `question | should_refuse | gold_pages` under one `Test - N` block per document; gold pages are
  PDF viewer page numbers.
  - 140 questions from the earlier set (TestPDF_1–12), unchanged.
  - 79 answerable questions on TestPDF_13–20, written with LLM assistance; each supporting passage was located
    by text search on its gold page and each question reviewed by the authors.
  - 36 near-miss unanswerable questions (on topic, but not answered in that document; absence confirmed by
    text search of the whole document) and 8 out-of-scope questions.
- `questions_v1_140_original.txt`: the earlier 140-question set, kept for provenance.

## privacyqa/: PrivacyQA (Ravichander et al., EMNLP 2019; MIT licence, `LICENSE_PrivacyQA`)

- `raw/policy_train_data.csv`, `raw/policy_test_data.csv` (*fetched*): the official release.
- `test_200.jsonl`: frozen 200-question subset of the official test split (8 policies; 166 answerable,
  34 unanswerable, every unanswerable question in that split), seed 42.
- Development set (built in code, `src/citeguard/adapters/privacyqa.py`): 150 questions from the train split
  (27 policies, none shared with the test set), seed 42.

## cuad/: CUAD v1 (Hendrycks et al., NeurIPS 2021 Datasets and Benchmarks; CC BY 4.0)

- `raw/CUAD_v1.json` (*fetched*): from the official Zenodo archive (record 4595826).
- `test_200.jsonl`: frozen stratified test set (100 answerable, 100 unanswerable; 167 contracts), seed 42.
- Development set (built in code, `src/citeguard/adapters/cuad.py`): 150 questions (75/75) from contracts not
  in the test set, seed 42. Two development contracts are near-duplicates of test contracts (TF-IDF cosine
  0.95 and 0.87); the paper reports a sensitivity analysis without them.