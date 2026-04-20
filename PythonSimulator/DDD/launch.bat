@echo off
REM ====================================================================
REM   DDD - Discret Drainage Dynamic - Lanceur DESKTOP (PyQt6 + PyVista)
REM
REM   Double-clique sur ce fichier pour :
REM     1. Creer un environnement virtuel Python (.venv) si absent
REM     2. Installer les dependances
REM     3. Lancer l'explorateur temps reel
REM
REM   Pour la version navigateur (Streamlit), utilise launch-web.bat
REM ====================================================================

setlocal enabledelayedexpansion

REM Se placer dans le dossier du script (meme si double-clic depuis ailleurs)
cd /d "%~dp0"

echo.
echo ============================================================
echo   DDD - Discret Drainage Dynamic - Explorateur temps reel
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
REM Check profond : on importe aussi les sous-modules qui cassent le plus
REM souvent en cas d'install corrompue (matplotlib.backends.registry p.ex.).
python -c "import PyQt6, pyvista, pyvistaqt, numpy; import matplotlib.pyplot; from matplotlib.backends import backend_registry" 2>nul
if errorlevel 1 (
    echo [2/3] Installation des dependances - 2-5 minutes la premiere fois...
    python -m pip install --upgrade pip --quiet
    REM --no-cache-dir : evite de reutiliser un wheel corrompu depuis le
    REM cache pip (ex: matplotlib.backends.registry manquant).
    python -m pip install --no-cache-dir -r requirements.txt
    if errorlevel 1 (
        echo [ERREUR] Echec de l'installation. Tentative de reinstallation forcee...
        python -m pip cache purge
        python -m pip install --force-reinstall --no-cache-dir -r requirements.txt
        if errorlevel 1 (
            echo [ERREUR] Echec apres reinstallation forcee.
            pause
            exit /b 1
        )
    )
    echo       OK
    echo.
) else (
    echo [2/3] Dependances deja installees.
    echo.
)

REM ----- Lancer l'application -------------------------------------------
echo [3/3] Lancement de l'explorateur temps reel...
echo.
echo   - Espace : play / pause
echo   - S      : un seul pas
echo   - R      : reset
echo   - Pour ARRETER, ferme la fenetre
echo.
echo ============================================================
echo.

python -m ddd.ui.desktop

REM Si l'app s'arrete, on garde la fenetre ouverte pour voir les
REM eventuels messages d'erreur.
echo.
echo L'explorateur s'est arrete.
pause
