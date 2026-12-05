# À sourcer avant d'utiliser BrickAgent : source scripts/brickagent_env.sh
# Formes de collision (python -m bricknet fetch-meshes), bibliothèque LDraw, Node 22 et rendu Mesa, tout hors dépôt dans data/.
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export BRICKNET_DATA="$R/data/bricknet_data"
export BRICKAGENT_LDRAW="$R/data/ldraw"
export PATH="$R/data/outils/node22/bin:$PATH"
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
