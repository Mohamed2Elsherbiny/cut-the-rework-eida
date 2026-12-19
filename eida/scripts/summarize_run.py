"""Print aggregate outcome/cost/verification metrics from an EIDA provenance JSONL.

Usage:
    python3 -m eida.scripts.summarize_run runs/eida_provenance.jsonl
"""
from __future__ import annotations

import argparse
import json

from eida.observability.provenance import load_records, summarize_provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    args = parser.parse_args()
    records = load_records(args.path)
    print(json.dumps(summarize_provenance(records), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
