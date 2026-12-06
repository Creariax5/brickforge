# À sourcer avant d'utiliser BrickAgent : source scripts/brickagent_env.sh
# Formes de collision (python -m bricknet fetch-meshes), bibliothèque LDraw, Node 22 et rendu Mesa, tout hors dépôt dans data/.
_bf_src="${BASH_SOURCE[0]:-$0}"
_bf_r="$(cd "$(dirname "$_bf_src")/.." && pwd)"
export BRICKNET_DATA="$_bf_r/data/bricknet_data"
export BRICKAGENT_LDRAW="$_bf_r/data/ldraw"
export PATH="$_bf_r/data/outils/node22/bin:$PATH"
export EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
unset _bf_src _bf_r
# Rendu photoréaliste (banc.rendre --moteur blender) : Python 3.13 à part, une seule fois :
#   uv venv -p 3.13 data/outils/rendu313 && VIRTUAL_ENV=data/outils/rendu313 uv pip install bricknet-render "bpy>=5.1"
#   data/outils/rendu313/bin/python -m bricknet_render fetch-glbs     (maillages des pièces, 323 Mio, dans BRICKNET_DATA)
