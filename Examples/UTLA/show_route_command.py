"""Show source preparation and attack commands for one transfer route."""

import argparse
import json
import shlex
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def routes():
    return {route['id']: route for route in json.loads((ROOT / 'cross_dataset_routes.json').read_text())['routes']}


def commands(route_id, source, target):
    catalog = routes()
    if route_id not in catalog:
        raise ValueError('Route must be one ID from --list')
    route = catalog[route_id]
    if source not in route['source_devices'] or target not in route['target_devices']:
        raise ValueError('Device IDs must be in the ranges shown by --list')
    script = REPO / route['script']
    source_script = REPO / route['source_script']
    assert script.is_file() and source_script.is_file()
    substitutions = {'source': source, 'target': target}
    attack_args = [argument.format(**substitutions) for argument in route['arguments']]
    source_args = [argument.format(**substitutions) for argument in route['source_arguments']]
    return script.parent, [source_script.name, *source_args], [script.name, *attack_args]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List parameterized transfer routes')
    parser.add_argument('--route', help='One route ID from cross_dataset_routes.json')
    parser.add_argument('--source-device', type=int, help='Source device ID')
    parser.add_argument('--target-device', type=int, help='Target device ID')
    args = parser.parse_args()
    catalog = routes()
    if args.list:
        for route in catalog.values():
            source = ','.join(map(str, route['source_devices']))
            target = ','.join(map(str, route['target_devices']))
            print(f"{route['id']}  source={source}  target={target}")
        return
    try:
        directory, source_command, attack_command = commands(args.route, args.source_device, args.target_device)
    except ValueError as error:
        parser.error(str(error))
    print('Working directory:', directory)
    print('Source preparation:', shlex.join(['python3', *source_command]))
    print('Attack:', shlex.join(['python3', *attack_command]))


if __name__ == '__main__':
    main()
