#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
    PYTHON_EXE=".venv/bin/python"
else
    PYTHON_EXE="python3"
fi

echo "=== [1/3] Uruchamianie 01_eda.py ==="
"$PYTHON_EXE" 01_eda.py

echo
echo "=== [2/3] Uruchamianie 02_modele.py ==="
"$PYTHON_EXE" 02_modele.py

echo
echo "=== [3/3] Uruchamianie 03_diagnostyka_i_istotnosc.py ==="
"$PYTHON_EXE" 03_diagnostyka_i_istotnosc.py

echo
echo "=== GOTOWE! Wszystkie wykresy i tabele zapisano w katalogu outputs/ ==="
