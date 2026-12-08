@echo off
chcp 65001 > nul
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo === [1/3] Uruchamianie 01_eda.py ===
"%PYTHON_EXE%" 01_eda.py
if errorlevel 1 (
    echo [BLAD] Skrypt 01_eda.py zakonczyl sie bledem. Przerywam.
    pause
    exit /b 1
)

echo.
echo === [2/3] Uruchamianie 02_modele.py ===
"%PYTHON_EXE%" 02_modele.py
if errorlevel 1 (
    echo [BLAD] Skrypt 02_modele.py zakonczyl sie bledem. Przerywam.
    pause
    exit /b 1
)

echo.
echo === [3/3] Uruchamianie 03_diagnostyka_i_istotnosc.py ===
"%PYTHON_EXE%" 03_diagnostyka_i_istotnosc.py
if errorlevel 1 (
    echo [BLAD] Skrypt 03_diagnostyka_i_istotnosc.py zakonczyl sie bledem. Przerywam.
    pause
    exit /b 1
)

echo.
echo === GOTOWE! Wszystkie wykresy i tabele zapisano w katalogu outputs/ ===
pause