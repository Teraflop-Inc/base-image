#!/bin/bash
# Sets up the kernel gym on a stock vastai/pytorch instance. The template sets two variables:
#   KGYM_SRC            this directory's raw URL, pinned to a commit
#   PROVISIONING_SCRIPT "$KGYM_SRC/setup.sh"
# Files land in ${WORKSPACE}/kernel-gym and `kgym` goes on PATH.
set -euo pipefail

: "${KGYM_SRC:?KGYM_SRC is not set}"
KGYM_HOME="${WORKSPACE:-/workspace}/kernel-gym"

# The grader and docs are refreshed on every new container, so a repinned template reaches a reused volume.
# Tasks and examples are never overwritten: the user may have edited them.
ALWAYS="kgym.py PROMPT.md README.md"
ONCE="tasks/rmsnorm/reference.py
tasks/silu-and-mul/reference.py
tasks/fused-elementwise-norm/reference.py
tasks/matmul-gelu-softmax/reference.py
examples/rmsnorm_triton.py
examples/compile_baseline.py"

fetch() {
    local dst="$KGYM_HOME/$1"
    mkdir -p "$(dirname "$dst")"
    curl -fsSL --retry 3 -o "$dst.part" "$KGYM_SRC/$1"
    mv "$dst.part" "$dst"
}
for f in $ALWAYS; do fetch "$f"; done
for f in $ONCE; do [[ -f "$KGYM_HOME/$f" ]] || fetch "$f"; done
mkdir -p "$KGYM_HOME/work"

cat > /usr/local/bin/kgym <<EOL
#!/bin/bash
export KGYM_HOME="$KGYM_HOME"
exec /venv/main/bin/python "$KGYM_HOME/kgym.py" "\$@"
EOL
chmod +x /usr/local/bin/kgym

# Triton builds a small C launcher per kernel, and load_inline needs ninja; the image may lack both.
if ! command -v gcc >/dev/null; then
    apt-get update -qq && apt-get install -y --no-install-recommends -qq build-essential
fi
. /venv/main/bin/activate
python -c "import ninja" 2>/dev/null || uv pip install -q ninja
echo "kernel gym ready in $KGYM_HOME: run 'kgym list'"
