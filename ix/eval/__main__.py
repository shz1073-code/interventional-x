"""One command for frozen runs and paired, provenance-checked comparisons."""
from __future__ import annotations

import argparse
from pathlib import Path

from ix.eval.harness import RunConfig, compare, run


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    runner = commands.add_parser('run')
    runner.add_argument('--suite', required=True)
    runner.add_argument('--profile', type=Path, required=True)
    runner.add_argument('--output', type=Path, required=True)
    comparison = commands.add_parser('compare')
    comparison.add_argument('run_a', type=Path)
    comparison.add_argument('run_b', type=Path)
    comparison.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'run':
        summary = run(RunConfig(args.suite, args.profile, args.output))
        print({'count': summary['count'], 'main_metric': summary['main_metric']})
    else:
        value = compare(args.run_a, args.run_b, args.output)
        print({key: row['paired'] for key, row in value['groups'].items()})


if __name__ == '__main__':
    main()
