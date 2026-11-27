"""Check recorded transfer examples and fixed-protocol evidence."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from generate_cases_md import render
from run_try_case import FAMILIES, resolve


ROOT = Path(__file__).resolve().parent


def read(relative):
    return json.loads((ROOT / relative).read_text())


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            sha.update(block)
    return sha.hexdigest()


def check_weights(cases):
    import torch

    for case in cases:
        source = torch.load(ROOT / case['source_model'], map_location='cpu', weights_only=True)
        final = torch.load(ROOT / case['observed_state'], map_location='cpu', weights_only=True)
        if case['family'] == 'sakura':
            source, final = source['model_state_dict'], final['model_state_dict']
            frozen = [key for key in source if key.startswith(('classifier_1.', 'final_classifier.'))]
        else:
            frozen = [key for key in source if not key.startswith('features_')]
        assert frozen and all(torch.equal(source[key], final[key]) for key in frozen), case['id']
    print('FROZEN_CLASSIFIERS_VERIFIED', len(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', action='store_true', help='Also compare frozen source and final classifier tensors')
    args = parser.parse_args()
    catalog = read('cases.json')
    cases = catalog['cases']
    expected_family_counts = {
        'sakura': 6,
        'xmega-em': 56,
        'xmega-power': 51,
        'xmega-em-to-power': 20,
        'xmega-power-to-em': 26,
    }
    assert len(cases) == 159 and len({case['id'] for case in cases}) == 159
    assert Counter(case['family'] for case in cases) == expected_family_counts
    assert all(case['observed_success'] for case in cases)
    assert all(case['family'] == 'sakura' or isinstance(case['observed_nge'], int) for case in cases)
    assert {(case['source_device'], case['target_device']) for case in cases if case['family'] == 'sakura'} == {
        (s, t) for s in range(1, 4) for t in range(1, 4) if s != t
    }
    assert {(case['source_device'], case['target_device']) for case in cases if case['family'] == 'xmega-em'} == {
        (s, t) for s in range(1, 9) for t in range(1, 9) if s != t
    }
    expected_xmega = {
        'xmega-em': {(s, t) for s in range(1, 9) for t in range(1, 9) if s != t},
        'xmega-power': {(s, t) for s in range(1, 9) for t in range(1, 9) if s != t},
        'xmega-em-to-power': {(s, t) for s in range(1, 9) for t in range(1, 9)},
        'xmega-power-to-em': {(s, t) for s in range(1, 9) for t in range(1, 9)},
    }
    assert set(FAMILIES) == set(expected_xmega)
    for family, pairs in expected_xmega.items():
        code_dir, source_modality, target_modality = FAMILIES[family]
        plan = read(f'{code_dir}/plan.json')
        actual = {
            (task['source_device'], task['target_device'])
            for task in plan['tasks']
            if task['source_modality'] == source_modality
            and task['target_modality'] == target_modality
            and (source_modality != target_modality or task['source_device'] != task['target_device'])
        }
        assert actual == pairs, (family, pairs - actual, actual - pairs)
        for source, target in pairs:
            definition, resolved_plan = resolve(family, source, target)
            assert resolved_plan == plan
            assert definition['id'] == f'{family}-{source}-to-{target}'
            task = plan['tasks'][definition['task_index']]
            assert task['seed'] == definition['seed']
            assert task['source_state_sha256'] == definition['source_model_sha256']
    route_catalog = read('cross_dataset_routes.json')
    routes = route_catalog['routes']
    expected_routes = {
        'sakura-to-xmega-em': (list(range(1, 4)), list(range(1, 9))),
        'sakura-to-xmega-power': (list(range(1, 4)), list(range(1, 9))),
        'ascadv1-to-xmega-em': ([1], list(range(1, 9))),
        'ascadv1-to-ascad-fixed': ([1], list(range(1, 4))),
        'ascadv2-to-ascadv1': ([1], [1]),
        'x86-to-xmega-power': ([1], list(range(1, 9))),
        'ches-to-xmega-power': ([1], list(range(1, 9))),
    }
    assert route_catalog['route_count'] == len(routes) == 7
    assert {route['id'] for route in routes} == set(expected_routes)
    for route in routes:
        assert (route['source_devices'], route['target_devices']) == expected_routes[route['id']]
        assert (ROOT.parents[1] / route['script']).is_file(), route['id']
        assert (ROOT.parents[1] / route['source_script']).is_file(), route['id']
        expected_args = (
            ['--mode', 'transfer', '--device', '{target}']
            if route['id'] == 'ches-to-xmega-power'
            else ['1', '{source}', '{target}', '0', '0']
            if route['id'] == 'ascadv2-to-ascadv1'
            else ['1', '{source}', '{target}']
        )
        assert route['arguments'] == expected_args
        expected_source_args = (
            ['1', '{source}'] if route['id'].startswith('sakura-')
            else ['1', '0'] if route['id'].startswith('ascadv1-')
            else [] if route['id'].startswith('ches-')
            else ['1']
        )
        assert route['source_arguments'] == expected_source_args
    audits = {
        'xmega-em': {(row['source'], row['target']): row for row in read('evidence/xmega-em-final-audit.json')['rows']},
        'xmega-power': {(row['source'], row['target']): row for row in read('evidence/xmega-power-final-audit.json')['rows']},
        'xmega-em-to-power': {(row['source'], row['target']): row for row in read('evidence/xmega-cross-final-audit.json')['rows'] if row['source_modality'] == 'EM'},
        'xmega-power-to-em': {(row['source'], row['target']): row for row in read('evidence/xmega-cross-final-audit.json')['rows'] if row['source_modality'] == 'Power'},
    }
    sakura_rows = {(row['source'], row['target']): row for row in read('evidence/sakura-matrix.json')['rows']}
    for family in audits:
        pairs = {(case['source_device'], case['target_device']) for case in cases if case['family'] == family}
        assert set(audits[family]) == pairs

    for case in cases:
        family = case['family']
        source, target = case['source_device'], case['target_device']
        assert case['id'] == f'{family}-{source}-to-{target}'
        for field, hash_field in (
            ('source_model', 'source_model_sha256'),
            ('observed_state', 'observed_state_sha256'),
            ('observed_result', 'observed_result_sha256'),
            ('training_review', 'training_review_sha256'),
        ):
            assert digest(ROOT / case[field]) == case[hash_field], (case['id'], field)
        plan = read(f"{case['code_dir']}/plan.json")
        task = plan['tasks'][case['task_index']]
        result = read(case['observed_result'])
        review = read(case['training_review'])
        assert not case['target_labels_loaded'] and case['classifier_unchanged']
        if family == 'sakura':
            assert task == {'source': source, 'target': target}
            assert plan['training']['epochs'] == 20
            assert plan['training']['target_attack_rows'] == [0, 200]
            assert review['task'] == task and review['completed']
            assert review['final_model_sha256'] == case['observed_state_sha256']
            assert review['target_labels_loaded'] is False and review['classifier_unchanged'] is True
            assert result['source'] == source and result['target'] == target and result['stage'] == 'utla'
            assert result['stable_mean_ge_zero'] == case['observed_value']
            assert result['ge_final'] == case['observed_final_mean_rank']
            assert case['observed_success'] == (result['ge_final'] == 0 and result['trials_recovered_stably'] == 100)
            summary = sakura_rows[(source, target)]
            assert summary['literal_evaluator_verified'] and summary['recovered'] == case['observed_success']
            assert summary['stable_mean_rank_zero'] == case['observed_value']
        else:
            assert task['method'] == 'utla' and result['task'] == review['task'] == task
            assert task['start'] == 'copy' and task['perturbation'] == 'clean'
            assert task['target_budget'] == 20000 and plan['training']['steps'] == 10000
            assert plan['training']['utla_adversarial_weight'] == 1.0
            assert plan['training']['utla_mmd_encoder_weight'] == 2.0
            assert plan['training']['utla_mmd_earlier_weight'] == 0.05
            assert task['source_modality'] == case['source_modality']
            assert task['target_modality'] == case['target_modality']
            assert task['source_device'] == source and task['target_device'] == target
            assert task['source_state_sha256'] == case['source_model_sha256']
            assert result['training_review_sha256'] == case['training_review_sha256']
            assert review['target_labels_loaded'] is False and review['target_plaintexts_loaded'] is False
            assert review['source_labels_loaded'] is False and review['score_data_loaded'] is False
            assert review['classifier_unchanged'] is True
            final = next(row for row in result['reports'] if row['state'] == 'adapt_10000')
            baseline = next(row for row in result['reports'] if row['state'] == 'no_adapt')
            assert final['state_sha256'] == case['observed_state_sha256']
            metric = final['summed_probability_nge']
            assert metric['nge_paper_integer_ge1'] == case['observed_nge']
            assert metric['rank_full'] == case['observed_rank']
            selected = final['prefixes'][str(case['attack_rows'])]['positive_top_key']
            assert selected == case['observed_selected_key']
            assert baseline['summed_probability_nge']['rank_full'] == case['observed_no_adapt_rank']
            assert case['observed_success'] == (selected == target) == (case['observed_rank'] == 1)
            audit = audits[family][(source, target)]
            assert audit['task'] == case['task_index'] and audit['state'] == 'adapt_10000'
            assert audit['positive_top_key'] == selected and audit['positive_true_key_rank'] == case['observed_rank']
            assert audit['nge_integer_ge1'] == case['observed_nge']

    random_plan = read('random-start/case.json')
    assert random_plan['variants'] == ['clean_no_adapt', 'clean_adapt']
    assert random_plan['execution']['seeds'] == list(range(42, 50))
    assert random_plan['execution']['jobs'] == 8
    assert not (ROOT / 'random-start/recorded_attack_results.csv').exists()
    assert digest(ROOT / 'random-start/models/source_native.pth') == random_plan['source_sha256']
    assert digest(ROOT / 'random-start/model.py') == random_plan['model_sha256']
    recorded = {
        str(path.relative_to(ROOT))
        for directory in ('sakura', 'xmega-em', 'xmega-power', 'xmega-cross')
        for category in ('recorded_states', 'recorded_results', 'recorded_training')
        for path in (ROOT / directory / category).iterdir() if path.is_file()
    }
    referenced = {
        case[field] for case in cases
        for field in ('observed_state', 'observed_result', 'training_review')
    }
    assert recorded == referenced, (recorded - referenced, referenced - recorded)
    assert (ROOT / 'CASES.md').read_text() == render()
    oversized = [str(path.relative_to(ROOT)) for path in ROOT.rglob('*') if path.is_file() and path.stat().st_size > 50_000_000]
    assert not oversized, oversized
    print('TRANSFER_EXAMPLES_VERIFIED', len(cases), expected_family_counts)
    print('PARAMETERIZED_XMEGA_FAMILIES_VERIFIED', len(FAMILIES))
    print('CROSS_DATASET_CODE_ROUTES_VERIFIED', len(routes))
    if args.weights:
        check_weights(cases)


if __name__ == '__main__':
    main()
