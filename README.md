# CiteGuard-RAG
### Who grades the grader? Measuring how much a RAG system's own verifier shapes its results

Code and evaluation data for **CiteGuard-RAG: Beyond Internal Validation in Evidence-Grounded Question
Answering** (Sumit Barua, Guan Hong, Halil Dursunoglu, Charles Rodgers, Alvis Fong; Department of Computer
Science, Western Michigan University). Manuscript under review; an earlier version is arXiv:2609.15830,
whose results this release overrides.

CiteGuard-RAG is a citation-constrained retrieval-augmented generation (RAG) pipeline that checks every answer
sentence against the passage it cites, regenerates once on failure, and otherwise refuses. The paper asks how
much evaluating such a verifier-gated system with its own acceptance check shapes the conclusions drawn about it.
Every delivered answer is therefore scored twice: by the system's runtime check and by an independent entailment
check the system never uses.

## System overview

### Runtime pipeline

```mermaid
flowchart TB
    A["PDF document + question"] --> B["Page-aware chunking"]
    B --> C["Hybrid retrieval<br/>dense + BM25"]
    C --> D["LLM generator<br/>cites a source in every sentence"]
    D --> E{"Refusal phrase?"}
    E -->|yes| R["Standardized refusal"]
    E -->|no| F["Citation repair"]
    F --> G{"Every sentence<br/>supported?"}
    G -->|yes| OK["Answer with citations"]
    G -->|"no, first answer:<br/>regenerate once"| D
    G -->|"no, after<br/>regeneration"| R

    classDef stage fill:#f5f5f5,stroke:#555,color:#111
    classDef decision fill:#fff8e1,stroke:#b38600,color:#111
    classDef output fill:#e8eef7,stroke:#1f5fad,color:#111
    class A,B,C,D,F stage
    class E,G decision
    class OK,R output
```

| Stage | Setting (frozen v2.2.0) |
|---|---|
| Chunking | 450 words, 90-word overlap, at most 2 pages |
| Retrieval | bge-base-en-v1.5 + BM25, dense weight 0.65, top 8 deduplicated, 4 passed to the generator |
| Validation | content-word overlap ≥ 0.10 OR all-MiniLM-L6-v2 similarity ≥ 0.40, every sentence must pass |

### Evaluation

```mermaid
flowchart LR
    S["Delivered outputs<br/>663 test questions"] --> RT["Runtime check<br/>the system's own validator"]
    S --> IND["Independent check<br/>NLI model the system never uses"]
    S --> HUM["Blinded human check<br/>63 responses, 2 annotators"]
    RT --> C["Compare conclusions"]
    IND --> C
    HUM --> C

    classDef stage fill:#f5f5f5,stroke:#555,color:#111
    classDef output fill:#e8eef7,stroke:#1f5fad,color:#111
    class S,RT,IND,HUM stage
    class C output
```

## What is here

| Path | Contents |
|---|---|
| `src/citeguard/` | the frozen system (version 2.2.0), runner, metrics and the analysis scripts |
| `configs/default.yaml` | the one configuration used for every dataset |
| `configs/ablations.yaml` | ablations and hosted generators, each a few overrides of the default |
| `data/housing/` | the tenant-law benchmark: 263 questions over 20 public documents, gold pages, and `sources.csv` (title, publisher, edition, source address and SHA-256 of each document) |
| `data/privacyqa/test_200.jsonl`, `data/cuad/test_200.jsonl` | the frozen 200-question test subsets |
| `scripts/fetch_data.py` | downloads the documents and raw datasets that are not redistributed here, and checks each against the paper's copy |
| `run.sh` | the single entry point |

Test predictions, independent-check scores and the human-check labels will be added once the human check is
complete.

## Evaluation sets

| Set | Documents | Questions (answerable / unanswerable) | Gold evidence |
|---|---|---|---|
| Tenant law (authors') | 20 guides, handbooks and legislative texts, 17 US states, 1979–2026 | 263 (195 / 68) | PDF page numbers |
| PrivacyQA (Ravichander et al., 2019) | 8 privacy policies, official test split | 200 (166 / 34) | expert-labelled segments |
| CUAD v1 (Hendrycks et al., 2021) | 167 commercial contracts | 200 (100 / 100) | annotated clause spans |

Development data for calibrated abstention: 150 PrivacyQA questions from the official train split and 150 CUAD
questions from contracts not in the test set. No test question was used to choose any setting.

## Setup (macOS or Linux)

Needs Python 3.10–3.12 and [Ollama](https://ollama.com/download).

```bash
bash run.sh setup                  # virtual environment, Ollama models, embedding and NLI models
python3 scripts/fetch_data.py      # PrivacyQA, CUAD and the tenant-law PDFs, each checksum-verified
bash run.sh smoke                  # a few minutes, offline check of the whole pipeline (no language model)
```

`fetch_data.py` reports any file it could not get or whose checksum differs from the paper's copy. Two tenant-law
documents (TestPDF_13 and TestPDF_19) have no stable download address yet; `sources.csv` names the edition to
obtain. Publishers sometimes replace a document with a newer edition at the same address; results on a different
edition can differ from the paper's.

## Reproducing the experiments

```bash
bash run.sh dev          # development runs, used only to fit calibrated abstention
bash run.sh housing      # test runs with the main system (Mistral 7B via Ollama)
bash run.sh privacyqa
bash run.sh cuad
bash run.sh ablations    # retrieval ablations (no language model) and language-model ablations
bash run.sh report       # calibration, metrics and the independent entailment check
```

Hosted generators (Claude Haiku 5.5, gpt-4.1-mini) need API keys: copy `.env.example` to `.env`, add your keys,
then `bash run.sh api-check` (three questions per model) and `bash run.sh api`. Spending is capped in
`configs/ablations.yaml`.

Every run writes one line per question and can be stopped and resumed by running the same command again;
`MAX_MINUTES=60 bash run.sh housing` works in sessions. A run folder records its configuration and refuses to
mix results from a changed one.

Statistics of the pre-specified analysis plan and the supplementary analyses, from saved predictions only:

```bash
PYTHONPATH=src python -m citeguard.stats           # 44 confirmatory tests, Holm correction, document bootstrap
PYTHONPATH=src python -m citeguard.supplementary   # retrieval breakdown, regeneration, sensitivity, independent check
```

## Frozen system

Chunks of 450 words (90 overlap); hybrid retrieval (BAAI/bge-base-en-v1.5 and BM25, weight 0.65) within the
question's document, top 8, of which 4 go to the generator; Mistral 7B Instruct at temperature 0, seed 0; citation
repair; sentence-level validation (content-word overlap ≥ 0.10 or all-MiniLM-L6-v2 similarity ≥ 0.40; every
sentence must pass); one regeneration with feedback; otherwise the standard refusal. Independent check:
cross-encoder/nli-deberta-v3-base, every sentence entailed (≥ 0.50) by its cited passage.

## Data licences

The code is MIT-licensed (`LICENSE`). PrivacyQA is released under the MIT licence
(`data/privacyqa/LICENSE_PrivacyQA`) and CUAD under CC BY 4.0; the test subsets here are derived from them. The
tenant-law questions and gold pages are the authors' work, released with the code. The tenant-law documents
themselves belong to their publishers and are not included; `scripts/fetch_data.py` retrieves them from the
addresses in `data/housing/sources.csv`.

## Citation

See `CITATION.cff`. Until the article is published, cite the preprint:

> Barua, S., Hong, G., Dursunoglu, H., Rodgers, C., & Fong, A. (2026). CiteGuard-RAG: A Validation-Centered AI System for Evidence-Grounded Question Answering. ArXiv. https://arxiv.org/abs/2609.15830