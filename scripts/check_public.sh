#!/bin/bash
# Run before every push. Inside a git repository it checks the files git tracks or would add with
# `git add -A` (ignored files such as .env, PDFs and results are skipped, because git never sees them);
# elsewhere it checks every file. Fails if anything that must stay private would be published:
# API keys, .env, PDFs, raw datasets, results, human-check files, large files, personal paths.
set -uo pipefail
cd "$(dirname "$0")/.."
fail=0
flag() { echo "  BLOCK  $1"; fail=1; }

echo "Checking $(pwd)"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  files=$(git ls-files --cached --others --exclude-standard | sort)
  echo "(files git tracks or would add; ignored files skipped)"
else
  files=$(find . -type f -not -path './.git/*' | sed 's|^\./||' | sort)
fi

while IFS= read -r f; do
  case "$f" in
    .env|*/.env)                       flag "$f (API keys file)" ;;
    *.pdf|*.PDF)                       flag "$f (PDF; publishers' documents are not redistributed)" ;;
    data/*/raw/*)                      flag "$f (raw dataset; fetched by scripts/fetch_data.py)" ;;
    results/*|results_user/*|legacy/*|cache/*) flag "$f (not part of the code release)" ;;
    *KEY*|*key_do_not_share*|*.xlsx|*annotator*|*Annotator*|*human_check*.html|*human_check*.zip)
      [ "$f" = "src/citeguard/human_check.py" ] || flag "$f (human-check material)" ;;
    *predictions.jsonl|*independent.json|*api_spend.json) flag "$f (run output)" ;;
  esac
  size=$(wc -c < "$f" | tr -d ' ')
  [ "$size" -gt 5000000 ] && flag "$f is $((size/1000000)) MB"
done <<< "$files"

# secrets and personal paths inside any text file (.env.example is allowed to name the variables)
hits=$(echo "$files" | tr '\n' '\0' | xargs -0 grep -IlE "sk-ant-[A-Za-z0-9_-]{10,}|sk-(proj-)?[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}" 2>/dev/null)
[ -n "$hits" ] && while IFS= read -r h; do flag "$h contains something that looks like an API key"; done <<< "$hits"
hits=$(echo "$files" | grep -v '^scripts/check_public.sh$' | tr '\n' '\0' | xargs -0 grep -IlE "/Users/[A-Za-z]|/home/[a-z]+/" 2>/dev/null)
[ -n "$hits" ] && while IFS= read -r h; do echo "  check  $h mentions a personal path:"; grep -nE "/Users/[A-Za-z]|/home/[a-z]+/" "$h" | head -3 | sed 's/^/           /'; done <<< "$hits"
grep -qE "^(ANTHROPIC|OPENAI)_API_KEY=.+" .env.example 2>/dev/null && grep -E "^(ANTHROPIC|OPENAI)_API_KEY=.{12,}" .env.example >/dev/null && flag ".env.example holds a value, not a placeholder"

n=$(echo "$files" | grep -c . | tr -d ' ')
echo "$n files would be published"
if [ "$fail" = 0 ]; then echo "PASSED: nothing private found."; else echo "FAILED: remove the files above before pushing."; exit 1; fi
