#!/usr/bin/env bash
# FRANQ-бейзлайн на уже собранном дампе (C4, 6000 вопросов): GPU-часть — компоненты FRANQ.
# Дамп НЕ пересобирается: читаются готовые ответы, пассажи и 10 RAG-сэмплов из dump_full.jsonl.
# Запуск из architect_folder/ (на поде, где лежит dump_full.jsonl), GPU >= 24 ГБ, ~30–60 минут.
#   export HF_HOME=/workspace/hf_cache   (там токен HF и Llama)
#   bash scripts/run_franq.sh
# Карта 16 ГБ: NO_PARAMPROB=1 bash scripts/run_franq.sh — без Llama и компонента ParametricProb
# (выпадает только композиция «claim-конфиг»; остальным ~4 ГБ видеопамяти).
# Резюмируется: при обрыве запустить ещё раз. Лог: franq_log.txt
set -euo pipefail
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
DUMP="${DUMP:-dump_full.jsonl}"
log() { echo "=== $(date '+%F %T') $* ===" | tee -a franq_log.txt; }
run() { "$@" 2>&1 | tee -a franq_log.txt; }

[[ -s "$DUMP" ]] || { echo "нет $DUMP"; exit 1; }
log "1/4 зависимости: код AlignScore авторов FRANQ, spaCy, NLTK, ROUGE"
[[ -d rag_uncertainty/sequence_level ]] || git clone -q https://github.com/stat-ml/rag_uncertainty.git
run pip install -q spacy nltk rouge-score
python -c "import spacy; spacy.load('en_core_web_sm')" 2>/dev/null || run python -m spacy download en_core_web_sm
run python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

log "2/4 вход: ответы, пассажи, сэмплы"
[[ -s franq_input.jsonl && franq_input.jsonl -nt "$DUMP" ]] || \
    run python -m dump_assembly.franq extract --dump "$DUMP" --out franq_input.jsonl

log "3/4 компоненты: AlignScore, SE, EigV, DegMat, LexSim, MaxNLI, ParametricProb, MSP"
for a in 1 2 3; do
    run python -m dump_assembly.franq run --input franq_input.jsonl --out franq_features.jsonl \
        --generator "$MODEL" --franq-repo rag_uncertainty/sequence_level --cache-dir "${HF_HOME:-$HOME/.cache}/alignscore" \
        ${NO_PARAMPROB:+--no-paramprob} \
        && break
    echo "  попытка $a упала, перезапуск — готовое не пересчитывается" | tee -a franq_log.txt; sleep 20
done

log "4/4 проверка"
echo "записей в franq_input: $(wc -l < franq_input.jsonl), в franq_features: $(wc -l < franq_features.jsonl)" \
    | tee -a franq_log.txt
echo "Дальше: bash scripts/run_franq_compare.sh (CPU; на поде или локально — нужны dump_final.jsonl и sidecar-файлы)"
