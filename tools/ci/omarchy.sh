#!/usr/bin/env bash
# Run only your own reviewed HEAD. The offline uv setup runs on the host.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
sha=$(git rev-parse --verify HEAD)
snapshot=$(mktemp -d /tmp/cvtl-ci.XXXXXXXX)
trap 'rm -rf -- "$snapshot"' EXIT
echo "Scientific preflight on $sha (tracked HEAD only)"
git archive "$sha" | tar -xf - -C "$snapshot"
cd "$snapshot"

# Read only the managed interpreter and the disposable checkout during tests.
python=$(uv python find --offline --managed-python 3.12)
uv sync --project python --locked --offline --dev --python "$python" --link-mode copy --quiet
runtime=$(dirname "$(dirname "$(readlink python/.venv/bin/python)")")
export snapshot runtime
run_suite() {
  echo "Starting $1"
  nice -n 10 bwrap --die-with-parent --new-session --unshare-all --cap-drop ALL \
    --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib /lib64 \
    --proc /proc --dev /dev --tmpfs /tmp --dir /tmp/home \
    --ro-bind "$runtime" "$runtime" --ro-bind "$snapshot" "$snapshot" \
    --chdir "$snapshot" --clearenv --setenv HOME /tmp/home --setenv LANG C.UTF-8 \
    --setenv PATH "$snapshot/python/.venv/bin:/usr/bin" --setenv PYTHONDONTWRITEBYTECODE 1 \
    --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 \
    --setenv MKL_NUM_THREADS 1 --setenv NUMEXPR_NUM_THREADS 1 \
    --setenv RUFF_CACHE_DIR /tmp/ruff \
    -- "$snapshot/python/.venv/bin/python" tools/ci/scientific.py "$1"
}
export -f run_suite
if (( $# == 0 )); then
  suites=$("$python" tools/ci/scientific.py matrix)
  names=$("$python" -c 'import json,sys; print(*json.loads(sys.argv[1]), sep="\n")' "$suites")
  mapfile -t all <<< "$names"
  set -- "${all[@]}"
fi
printf '%s\0' "$@" | xargs -0 -n 1 -P "${CI_JOBS:-3}" bash -c 'run_suite "$1"' _
