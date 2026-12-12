#!/bin/bash
# CiteGuard-RAG — one entry point. Run from this folder:
#
#   bash run.sh setup        install everything (once)
#   bash run.sh smoke        2-minute offline check of the whole pipeline (no language model)
#   bash run.sh dev          dev runs used ONLY to fit calibrated abstention (PrivacyQA + CUAD dev)
#   bash run.sh housing      test run: housing (263 questions)
#   bash run.sh privacyqa    test run: PrivacyQA (200)
#   bash run.sh cuad         test run: CUAD (200)
#   bash run.sh ablations    retrieval ablations (no language model) + language-model ablations
#   bash run.sh api-check    3 questions per hosted model, to test the API keys (costs under 1 cent)
#   bash run.sh api          generator comparison: Claude Haiku + GPT mini on all 3 test sets (budget-capped)
#   bash run.sh spend        API money spent so far
#   bash run.sh report       calibrate on dev, then write results/summary/
#   bash run.sh status       what is finished
#
# Every run step can be stopped at any time (Ctrl-C, closing the lid) and resumed by running the
# same command again. To work in sessions, add a time limit:   MAX_MINUTES=60 bash run.sh housing
# To be gentler on the CPU, edit configs/default.yaml: generation.num_thread, run.sleep_seconds.
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONWARNINGS="ignore::FutureWarning" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
LIMIT_ARGS=()
[ -n "$MAX_MINUTES" ] && LIMIT_ARGS+=(--max-minutes "$MAX_MINUTES")

py() { if [ -x .venv/bin/python ]; then .venv/bin/python "$@"; else python3 "$@"; fi; }
awake() { if command -v caffeinate >/dev/null 2>&1; then caffeinate -i "$@"; else "$@"; fi; }
cg() { awake env PYTHONPATH="$PYTHONPATH" "$(command -v .venv/bin/python || command -v python3)" -m citeguard.runner "$@"; }
need_ollama() {
  curl -s http://localhost:11434/api/tags >/dev/null 2>&1 || { echo "Ollama is not running. Open the Ollama app (or run: ollama serve), then try again."; exit 1; }
}
load_env() { if [ -f .env ]; then set -a; . ./.env; set +a; fi; }
gen_pairs() { py -c "import yaml;a=yaml.safe_load(open('configs/ablations.yaml')).get('generators',{});print(' '.join(f'{n}:{d}' for n,s in a.items() for d in s['datasets']))"; }
run_test() { need_ollama; cg run --dataset "$1" --split test --config "${2:-main}" "${LIMIT_ARGS[@]}"; }

case "$1" in
  setup)
    command -v ollama >/dev/null || { echo "Install Ollama first: https://ollama.com/download"; exit 1; }
    PY=""
    for c in python3.12 python3.11 python3.10; do command -v $c >/dev/null && { PY=$c; break; }; done
    [ -z "$PY" ] && { echo "Needs Python 3.10–3.12:  brew install python@3.12"; exit 1; }
    [ -d .venv ] || "$PY" -m venv .venv
    .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -q -r requirements.txt
    curl -s http://localhost:11434/api/tags >/dev/null 2>&1 || (ollama serve >/dev/null 2>&1 &) ; sleep 3
    ollama pull mistral && ollama pull qwen2.5:7b-instruct
    .venv/bin/python - <<'EOF'
from sentence_transformers import SentenceTransformer, CrossEncoder
for m in ["BAAI/bge-base-en-v1.5", "all-MiniLM-L6-v2", "intfloat/e5-base-v2"]:
    SentenceTransformer(m); print("ready:", m)
CrossEncoder("cross-encoder/nli-deberta-v3-xsmall"); print("ready: NLI (system)")
CrossEncoder("cross-encoder/nli-deberta-v3-base"); print("ready: NLI (independent check)")
EOF
    echo "Setup complete. Next: bash run.sh smoke" ;;
  smoke)
    rm -rf results/_smoke
    for ds in housing privacyqa cuad; do cg --results results/_smoke --fake run --dataset $ds --split test --limit 8; done
    for ds in privacyqa cuad; do cg --results results/_smoke --fake run --dataset $ds --split dev --limit 30; done
    cg --results results/_smoke --fake run --dataset housing --split test --config validation_off --limit 8
    cg --results results/_smoke --fake calibrate || true
    cg --results results/_smoke --fake report
    echo "Smoke test passed (numbers are meaningless: no real model). Next: bash run.sh dev" ;;
  dev)       need_ollama; for ds in privacyqa cuad; do cg run --dataset $ds --split dev "${LIMIT_ARGS[@]}"; done ;;
  housing|privacyqa|cuad) run_test "$1" "$2" ;;
  ablations)
    cg retrieval-ablations
    need_ollama
    for pair in $(py -c "import yaml;a=yaml.safe_load(open('configs/ablations.yaml'))['full'];print(' '.join(f'{n}:{d}' for n,s in a.items() for d in s['datasets']))"); do
      cg run --dataset "${pair#*:}" --split test --config "${pair%%:*}" "${LIMIT_ARGS[@]}"
    done ;;
  api-check)
    load_env; rm -rf results/_apicheck
    for g in $(py -c "import yaml;print(' '.join(yaml.safe_load(open('configs/ablations.yaml')).get('generators',{})))"); do
      cg --results results/_apicheck run --dataset housing --split test --config "$g" --limit 3
    done
    py -c "import json;d=json.load(open('results/_apicheck/api_spend.json'));[print(k, v['models_served'], v['calls'], 'calls', '\$'+format(v['usd'],'.4f'), *v['notes']) for k,v in d['runs'].items()]"
    rm -rf results/_apicheck; echo "API check passed. Next: bash run.sh api" ;;
  api)
    load_env
    for pair in $(gen_pairs); do cg run --dataset "${pair#*:}" --split test --config "${pair%%:*}" "${LIMIT_ARGS[@]}"; done
    bash "$0" spend ;;
  spend)
    py -c "import json,os;p='results/api_spend.json';d=json.load(open(p)) if os.path.exists(p) else {'total_usd':0,'runs':{}};[print(f\"{k:28s} {v['calls']:5d} calls  \${v['usd']:.4f}\") for k,v in d['runs'].items()];print(f\"total: \${d['total_usd']:.4f}\")" ;;
  report)    cg calibrate || echo "(calibration skipped: finish 'bash run.sh dev' first)"; cg report ;;
  status)    cg status ;;
  all)       bash "$0" dev && bash "$0" housing && bash "$0" privacyqa && bash "$0" cuad && bash "$0" ablations && bash "$0" report ;;
  *)         sed -n '2,17p' "$0" ;;
esac