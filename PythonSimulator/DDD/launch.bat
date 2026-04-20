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

REM ----- Selection GPU + routing vers la carte graphique dediee --------
REM Sur les laptops hybrides (iGPU + dGPU), Windows route Python vers
REM l'iGPU par defaut. Pour OpenGL (notre cas via VTK), la cle registry
REM UserGpuPreferences ne suffit PAS : il faut ecrire dans la base DRS
REM de NVIDIA (Driver Settings). On le fait via nvidiaProfileInspector
REM (Orbmu2k, open-source MIT) telecharge automatiquement au premier
REM lancement.
REM
REM Pour isoler le profil NVIDIA a notre seule app (et pas a toutes les
REM autres installations Python de la machine), on duplique python.exe
REM en ddd_python.exe dans la venv -> le profil DRS cible ce nom unique.
echo ------------------------------------------------------------
echo   Cartes graphiques detectees par Windows :
powershell -NoProfile -Command "Get-CimInstance Win32_VideoController | ForEach-Object { '     - ' + $_.Name + '   [driver ' + $_.DriverVersion + ']' }" 2>nul
echo.
echo   Choix de la carte graphique (3 sec, defaut = dGPU haute perf)
echo     [1] Economie d'energie (iGPU integre)
echo     [2] Hautes performances (NVIDIA/dGPU dedie)    ^<-- defaut
echo     [3] Auto (Windows decide)
choice /c 123 /t 3 /d 2 /n /m "   Ton choix : "
set GPUCHOICE=%errorlevel%
REM  Syntaxe set "VAR=val" (quotee) -> strippe les espaces trailing, evite
REM  le piege classique "set FORCE_DGPU=1 )" qui stocke "1 " avec espace.
if "%GPUCHOICE%"=="1" (
    set "GPUVAL=1"
    set "GPULABEL=iGPU eco"
    set "FORCE_DGPU=0"
) else if "%GPUCHOICE%"=="2" (
    set "GPUVAL=2"
    set "GPULABEL=dGPU haute perf"
    set "FORCE_DGPU=1"
) else (
    set "GPUVAL=0"
    set "GPULABEL=auto"
    set "FORCE_DGPU=0"
)
echo   [debug] GPUCHOICE=[%GPUCHOICE%] FORCE_DGPU=[%FORCE_DGPU%]

REM --- (1) Cle registry Windows (pour les apps qui utilisent DXGI) ---
set "PYEXE=%~dp0.venv\Scripts\python.exe"
set "PYWEXE=%~dp0.venv\Scripts\pythonw.exe"
set "DDDPY=%~dp0.venv\Scripts\ddd_python.exe"
reg add "HKCU\Software\Microsoft\DirectX\UserGpuPreferences" /v "%PYEXE%"  /t REG_SZ /d "GpuPreference=%GPUVAL%;" /f >nul 2>&1
reg add "HKCU\Software\Microsoft\DirectX\UserGpuPreferences" /v "%PYWEXE%" /t REG_SZ /d "GpuPreference=%GPUVAL%;" /f >nul 2>&1
reg add "HKCU\Software\Microsoft\DirectX\UserGpuPreferences" /v "%DDDPY%"  /t REG_SZ /d "GpuPreference=%GPUVAL%;" /f >nul 2>&1

REM --- (2) ddd_python.exe = copie de python.exe (isole pour DRS) ------
REM Recopie systematique (cheap, garantit qu'on reste sync avec la venv).
copy /Y "%PYEXE%" "%DDDPY%" >nul
if not exist "%DDDPY%" echo   [WARN] Copie de ddd_python.exe echouee.

REM --- (3) Si l'utilisateur veut la dGPU : NVIDIA Profile Inspector ---
set "NPI_EXE=%~dp0tools\nvidiaProfileInspector.exe"
set "NPI_NIP=%~dp0tools\ddd_nvidia_profile.nip"
set "NPI_URL=https://github.com/Orbmu2k/nvidiaProfileInspector/releases/download/2.4.0.6/nvidiaProfileInspector.zip"
if "%FORCE_DGPU%"=="1" goto :apply_dgpu_profile
goto :skip_dgpu_profile

:apply_dgpu_profile
if exist "%NPI_EXE%" goto :import_nip
echo   [dGPU] Premier lancement : telechargement de nvidiaProfileInspector...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; try { $z = Join-Path '%~dp0tools' 'npi.zip'; Invoke-WebRequest -Uri '%NPI_URL%' -OutFile $z -UseBasicParsing; Expand-Archive -Path $z -DestinationPath '%~dp0tools' -Force; Remove-Item $z -Force; Write-Host '   Telechargement OK.' } catch { Write-Host ('   Echec: ' + $_.Exception.Message); exit 1 }"
if errorlevel 1 echo   [dGPU] Echec du telechargement - fallback registry uniquement.
if not exist "%NPI_EXE%" (
    echo   [WARN] nvidiaProfileInspector.exe introuvable apres download.
    goto :skip_dgpu_profile
)

:import_nip
echo   [dGPU] Application du profil NVIDIA pour ddd_python.exe...
echo         NPI  = "%NPI_EXE%"
echo         NIP  = "%NPI_NIP%"
echo         DDDPY= "%DDDPY%"
REM  On laisse les messages d'erreur s'afficher (pas de redirection vers nul).
"%NPI_EXE%" -silentImport "%NPI_NIP%"
echo   [dGPU] Code de retour NPI = %errorlevel%

:skip_dgpu_profile

echo   -^> GPU prefere : %GPULABEL%
echo ------------------------------------------------------------
echo.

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

REM On lance via ddd_python.exe pour que le profil NVIDIA s'applique.
REM Si la copie a foire, fallback sur python classique.
if exist "%DDDPY%" (
    "%DDDPY%" -m ddd.ui.desktop
) else (
    python -m ddd.ui.desktop
)

REM Si l'app s'arrete, on garde la fenetre ouverte pour voir les
REM eventuels messages d'erreur.
echo.
echo L'explorateur s'est arrete.
pause
