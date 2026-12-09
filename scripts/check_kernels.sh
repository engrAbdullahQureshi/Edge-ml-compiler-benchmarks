#!/bin/bash
# Poll run status and live logs for the three Kaggle benchmark kernels.
# Reads credentials from the environment; never hardcode tokens here.
#   export KAGGLE_API_TOKEN=...
set -euo pipefail

: "${KAGGLE_API_TOKEN:?set KAGGLE_API_TOKEN before running}"
KAGGLE_USER="${KAGGLE_USER:-abdullah54321}"

python3 - "$@" <<'PYEOF'
import json, os, sys
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()
user = os.environ.get('KAGGLE_USER', 'abdullah54321')
tail_n = int(sys.argv[1]) if len(sys.argv) > 1 else 1200

for slug in ['bench-tvm', 'bench-llamacpp', 'bench-litert']:
    ref = f'{user}/{slug}'
    try:
        status = api.kernels_status(ref)
    except Exception as e:
        status = f'status err: {e!r}'[:120]
    try:
        logs = api.kernels_logs(ref)
        data = json.loads(logs) if isinstance(logs, str) and logs.strip() else []
        text = ''.join(e.get('data', '') for e in data)
    except Exception as e:
        text = f'logs err: {e!r}'[:200]
    checks = [l for l in text.splitlines() if l.startswith(('[PASS]', '[FAIL]'))]
    print('=' * 70)
    print(slug, '->', status)
    print(f'log chars: {len(text)}, checks seen: {len(checks)}')
    for c in checks[-12:]:
        print('   ', c[:140])
    print('--- tail ---')
    print(text[-tail_n:])
PYEOF
