#!/bin/bash
# Prepare the smoke root: a directory nn-dataset treats as LEMUR root, with a
# COPY of the database, so smoke runs never write to the real LEMUR.
#   GATEX_SMOKE_ROOT=/path/to/smoke moe_experiments/q3_scripts/make_smoke_root.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SMOKE="${GATEX_SMOKE_ROOT:?set GATEX_SMOKE_ROOT}"
mkdir -p "$SMOKE/db"
ln -sfn "$ROOT/ab" "$SMOKE/ab"
cp "$ROOT/README.md" "$SMOKE/README.md"
cp "$ROOT/db/ab.nn.db" "$SMOKE/db/ab.nn.db"
echo "smoke root ready: $SMOKE (export GATEX_SMOKE_ROOT=$SMOKE for gatex and the verifier)"
