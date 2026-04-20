@echo off
REM ====================================================================
REM   DDD - Discret Drainage Dynamic - Lanceur NAVIGATEUR (Streamlit)
REM
REM   Version "web" pour partage facile : l'UI tourne dans ton navigateur,
REM   les mises a jour sont en request/response (pas temps reel).
REM
REM   Pour la version temps reel (desktop), utilise launch.bat a la place.
REM ====================================================================

setlocal enabledelayedexpansion

REM Se placer dans le dossier du script (meme si double-clic depuis ailleurs)
cd /d "%~dp0"

echo.
echo ============================================================
echo   DDD - Discret Drainage Dynamic - Version navigateur
echo ============================================================
echo.

REM ----- Verifier que Python est installe -------------------------------
where python >nul 2>nul
if errorlevel 1 (
    echo [ERREUR] Python n'est pas installe ou pas dans le PATH.
    echo.
    echo   Telecharge Python 3.10+ depuis :
    echo     https://www.python.org/downloads/
    echo   Pendant l'installation, coche "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

REM ----- Creer l'environnement virtuel si absent -----------------------
if not exist ".venv" (
    echo [1/3] Creation de l'environnement virtuel Python...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERREUR] Impossible de creer l'environnement virtuel.
        pause
        exit /b 1
    )
    echo       OK
    echo.
) else (
    echo [1/3] Environnement virtuel deja present.
    echo.
)

REM ----- Activer la venv ------------------------------------------------
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo [ERREUR] Impossible d'activer l'environnement virtuel.
    pause
    exit /b 1
)

REM ----- Installer les dependances si necessaire -----------------------
python -c "import streamlit, numpy, plotly, matplotlib, scipy" 2>nul
if errorlevel 1 (
    echo [2/3] Installation des dependances - 1-3 minutes la premiere fois...
    python -m pip install --upgrade pip --quiet
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERREUR] Echec de l'installation.
        pause
        exit /b 1
    )
    echo       OK
    echo.
) else (
    echo [2/3] Dependances deja installees.
    echo.
)

REM ----- Lancer l'application -------------------------------------------
echo [3/3] Lancement du simulateur...
echo.
echo Le navigateur va s'ouvrir sur http://localhost:8501
echo.
echo   - Pour ARRETER, ferme cette fenetre ou appuie sur Ctrl+C
echo   - Pour RELANCER plus tard, double-clique de nouveau sur launch.bat
echo.
echo ============================================================
echo.

python -m streamlit run ddd\ui\app.py

REM Si Streamlit s'arrete, on garde la fenetre ouverte pour voir les
REM eventuels messages d'erreur.
echo.
echo Le simulateur s'est arrete.
pause
