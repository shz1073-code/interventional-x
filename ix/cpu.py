"""CPU-only P0-1A stages, with no language-model imports or GPU capabilities."""
from __future__ import annotations

import argparse

from ix.obs.cpu_runtime import assert_cpu_only


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['data', 'features', 'baselines',
                                        'dependencies', 'report'])
    stage = parser.parse_args().stage
    assert_cpu_only()
    if stage == 'data':
        from ix.data.cpu_protocol import prepare_protocol
        from ix.audit.dedup_candidates import audit_candidates

        prepare_protocol()
        audit_candidates()
    elif stage == 'features':
        from ix.features.motion_profile import extract_features, build_profile

        extract_features()
        build_profile()
    elif stage == 'baselines':
        from ix.eval.cpu_baselines import run_baselines

        run_baselines()
    elif stage == 'dependencies':
        from ix.audit.dep_graph import build_blueprint

        build_blueprint()
    elif stage == 'report':
        from ix.eval.cpu_report import render

        render()
    assert_cpu_only()


if __name__ == '__main__':
    main()
