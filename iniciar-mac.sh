#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

venv_python=.venv/bin/python
if [[ ! -x "$venv_python" ]]; then
    python_command="${PYTHON:-python3.12}"
    if ! command -v "$python_command" >/dev/null 2>&1; then
        printf '%s\n' 'Instalá Python 3.12 para macOS y volvé a ejecutar este archivo.' >&2
        exit 1
    fi
    "$python_command" -m venv .venv
fi

if [[ ! -f .venv/.rag-dependencies-ready ]]; then
    "$venv_python" -m pip install chromadb sentence-transformers rank-bm25 requests streamlit
    touch .venv/.rag-dependencies-ready
fi

if [[ ! -f chroma_db/.rag-index-ready ]]; then
    "$venv_python" scripts/03_build_vectordb.py --input_json \
        data/processed/chunks_pdfs.json \
        data/processed/chunks_correlatividades_ing_sistemas_2024.json \
        data/processed/chunks_correlatividades_lic_sistemas_2024.json \
        data/processed/chunks_correlatividades_ing_mecatronica_2024.json
    touch chroma_db/.rag-index-ready
fi

exec "$venv_python" -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
