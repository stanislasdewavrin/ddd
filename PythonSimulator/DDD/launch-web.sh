#!/usr/bin/env bash
# =====================================================================
#   DDD — Discret Drainage Dynamic — Lanceur NAVIGATEUR (Streamlit)
#
#   Version "web" pour partage facile : l'UI tourne dans ton navigateur,
#   les mises à jour sont en request/response (pas temps réel).
#
#   Pour la version temps réel (desktop), utilise ./launch.sh à la place.
#
#   Utilisation :
#     1. Ouvre un Terminal
#     2. Tape : cd <chemin du dossier DDD>
#     3. Tape : ./launch-web.sh
# =====================================================================

set -e

# Se placer dans le dossier du script (même si appelé depuis ailleurs)
cd "$(dirname "$0")"

echo
echo "============================================================"
echo "  DDD — Discret Drainage Dynamic — Version navigateur"
echo "============================================================"
echo

# ----- Détection d'une commande python valide -----------------------
if command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON="python"
else
    echo "[ERREUR] Aucun Python trouvé."
    echo
    echo "  macOS : installe Python 3 via https://www.python.org/downloads/"
    echo "         ou avec Homebrew : brew install python"
    echo "  Linux : sudo apt install python3 python3-venv   (Debian/Ubuntu)"
    echo
    exit 1
fi

# Vérifier la version minimum (3.9)
PY_VERSION=$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)
if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 9 ]; }; then
    echo "[ERREUR] Python 3.9+ requis (détecté : $PY_VERSION)."
    exit 1
fi

# ----- Création de l'environnement virtuel -------------------------
if [ ! -d ".venv" ]; then
    echo "[1/3] Création de l'environnement virtuel Python..."
    "$PYTHON" -m venv .venv
    echo "      OK"
    echo
else
    echo "[1/3] Environnement virtuel déjà présent."
    echo
fi

# ----- Activation --------------------------------------------------
# shellcheck source=/dev/null
source .venv/bin/activate

# ----- Installation des dépendances --------------------------------
if python -c "import streamlit, numpy, plotly, matplotlib, scipy" 2>/dev/null; then
    echo "[2/3] Dépendances déjà installées."
    echo
else
    echo "[2/3] Installation des dépendances — 1 à 3 minutes la première fois..."
    python -m pip install --upgrade pip --quiet
    python -m pip install -r requirements.txt
    echo "      OK"
    echo
fi

# ----- Lancement de Streamlit --------------------------------------
echo "[3/3] Lancement du simulateur..."
echo
echo "  Le navigateur devrait s'ouvrir sur http://localhost:8501"
echo
echo "  - Pour ARRÊTER : Ctrl+C dans ce terminal"
echo "  - Pour RELANCER plus tard : ./launch.sh"
echo
echo "============================================================"
echo

python -m streamlit run ddd/ui/app.py
