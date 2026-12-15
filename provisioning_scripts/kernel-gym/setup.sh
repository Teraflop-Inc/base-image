#!/bin/bash
# Sets up the kernel gym on a stock vastai/pytorch instance. The template sets two variables:
#   KGYM_SRC            this directory's raw URL, pinned to a commit
#   PROVISIONING_SCRIPT "$KGYM_SRC/setup.sh"
# Files land in ${WORKSPACE}/kernel-gym and `kgym` goes on PATH.
set -euo pipefail

: "${KGYM_SRC:?KGYM_SRC is not set}"
KGYM_HOME="${WORKSPACE:-/workspace}/kernel-gym"

FILES="kgym.py PROMPT.md README.md
tasks/rmsnorm/reference.py
tasks/silu-and-mul/reference.py
tasks/fused-elementwise-norm/reference.py
tasks/matmul-gelu-softmax/reference.py
examples/rmsnorm_triton.py
examples/compile_baseline.py"

# Never overwrite a file the user may have edited (a reused volume keeps their work).
for f in $FILES; do
    dst="$KGYM_HOME/$f"
    [[ -f "$dst" ]] && continue
    mkdir -p "$(dirname "$dst")"
    curl -fsSL --retry 3 -o "$dst.part" "$KGYM_SRC/$f"
    mv "$dst.part" "$dst"
done
mkdir -p "$KGYM_HOME/work"

# Triton builds a small C launcher per kernel, and load_inline needs ninja; the image may lack both.
if ! command -v gcc >/dev/null; then
    apt-get update -qq && apt-get install -y --no-install-recommends -qq build-essential
fi
. /venv/main/bin/activate
python -c "import ninja" 2>/dev/null || uv pip install -q ninja

cat > /usr/local/bin/kgym <<EOL
#!/bin/bash
export KGYM_HOME="$KGYM_HOME"
exec /venv/main/bin/python "$KGYM_HOME/kgym.py" "\$@"
EOL
chmod +x /usr/local/bin/kgym
echo "kernel gym ready in $KGYM_HOME: run 'kgym list'"
