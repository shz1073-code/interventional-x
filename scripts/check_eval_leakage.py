"""Required CPU CI gate for literal golden/redteam contamination."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ix.audit.eval_leakage import check


def main() -> None:
    result = check()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(not result['passed'])


if __name__ == '__main__':
    main()
