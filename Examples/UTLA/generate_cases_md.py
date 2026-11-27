"""Render the transfer example table from the case catalog."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FAMILIES = (
    ('sakura', 'Sakura device to device'),
    ('xmega-em', 'XMEGA EM to EM'),
    ('xmega-power', 'XMEGA Power to Power'),
    ('xmega-em-to-power', 'XMEGA EM to Power'),
    ('xmega-power-to-em', 'XMEGA Power to EM'),
)


def render():
    cases = json.loads((ROOT / 'cases.json').read_text())['cases']
    assert len({case['id'] for case in cases}) == len(cases)
    assert all(case['observed_success'] for case in cases)
    grouped = defaultdict(list)
    for case in cases:
        if case['family'] == 'sakura':
            assert isinstance(case['observed_value'], int)
        else:
            assert isinstance(case['observed_nge'], int)
        grouped[case['family']].append(case)
    assert set(grouped) == {family for family, _ in FAMILIES}
    lines = [
        '# Fixed-protocol UTLA examples',
        '',
        f'This catalog contains one archived final-state example for each of {len(cases)} listed pairs. '
        'Each XMEGA example has a finite analytic `N_GE` under the fixed positive score. '
        'Sakura reports its separate empirical stable-zero trace count. '
        'The table reports the listed examples; the four XMEGA transfer families can also be run with '
        '[run_try_case.py](run_try_case.py) and source and target device parameters. '
        'Seven other transfer routes are documented in [CROSS_DATASET_ROUTES.md](CROSS_DATASET_ROUTES.md).',
        '',
        'Run [reproduce_nge.py](reproduce_nge.py) with a case ID and the public dataset root to recompute the listed trace count from its archived final state. '
        'The source model, final state, training review, result, and their hashes are mapped in [cases.json](cases.json).',
        '',
    ]
    for family, title in FAMILIES:
        rows = grouped[family]
        lines += [
            f'## {title} ({len(rows)} examples)',
            '',
            '| Case ID | Source → target | Final selected key | Trace count |',
            '|---|---:|---:|---:|',
        ]
        for case in rows:
            selected = 'trial-wise' if family == 'sakura' else str(case['observed_selected_key'])
            count = case['observed_value'] if family == 'sakura' else case['observed_nge']
            lines.append(
                f"| `{case['id']}` | {case['source_device']} → {case['target_device']} | {selected} | {count} |"
            )
        lines.append('')
    lines += [
        'The XMEGA trace count is the first analytic integer GE=1 crossing. '
        'The Sakura count is the first evaluated trace prefix where mean empirical rank reaches zero and remains there across 100 fixed shuffles. '
        'These two metrics should be named separately when reporting a result.',
        '',
    ]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Replace CASES.md with the generated table')
    parser.add_argument('--check', action='store_true', help='Check that CASES.md matches the generated table')
    args = parser.parse_args()
    if args.write and args.check:
        parser.error('Choose --write or --check')
    content = render()
    path = ROOT / 'CASES.md'
    if args.write:
        path.write_text(content)
    elif args.check:
        assert path.read_text() == content, 'CASES.md is out of date'
        print('CASE_TABLE_VERIFIED')
    else:
        print(content, end='')


if __name__ == '__main__':
    main()
