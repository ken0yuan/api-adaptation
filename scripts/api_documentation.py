"""Resolve a run's retained API document for generators, reviewers and designers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from adaptation_target import run_target


def documentation_for(run_dir, api, *, database_api=None, task=None):
    run = Path(run_dir).resolve()
    state_path = run/'adapt-information.json'
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_text(encoding='utf-8'))
    if 'api-docs' not in state:
        return None  # Independent or historical tasks can still use source/docstrings.
    mapping = state['api-docs']
    if not isinstance(mapping, dict):
        raise ValueError('api-docs must be an API-to-local-path object')
    target = run_target(run)
    if target is None:
        raise ValueError('API document version needs basic_information.json')
    version = 'main' if target[0] == 'API支持数据' else target[0].removeprefix('API支持数据_')
    queries = [task.removeprefix('adapt-')] if task else []
    queries.extend(n for n in [api, database_api] if n)
    candidates = []
    for name in queries:
        candidates.append(name)
        if name == 'Tensor' or name.startswith('Tensor.'):
            candidates.append('torch.' + name)
        elif name == 'torch.Tensor' or name.startswith('torch.Tensor.'):
            candidates.append(name[len('torch.'):])
    key = next((n for n in candidates if n in mapping), None)
    if key is None:
        raise ValueError(f'{api}: current run has no API document mapping')
    value = mapping[key]
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f'{api}: API document path must be relative to the run')
    folder = (run/'api-docs'/version).resolve()
    path = (run/value).resolve()
    if not folder.is_relative_to(run) or not path.is_relative_to(folder) or not path.is_file():
        raise ValueError(f'{api}: API document is missing or outside this run/version')
    manifest_path = folder/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('docs_version') != version:
        raise ValueError(f'{api}: API document version differs from the task')
    entry = manifest.get('apis', {}).get(key)
    if not isinstance(entry, dict) or entry.get('path') != value:
        raise ValueError(f'{api}: API document mapping differs from its manifest')
    with path.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    if sha != entry.get('sha256'):
        raise ValueError(f'{api}: API document SHA256 mismatch')
    if not isinstance(entry.get('url'), str) or not entry['url'].startswith(f'https://docs.pytorch.org/docs/{version}/'):
        raise ValueError(f'{api}: API document URL differs from the task version')
    return {'path':str(path), 'manifest':str(manifest_path), 'version':version,
            'url':entry['url'], 'sha256':sha}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--api', required=True)
    parser.add_argument('--database-api')
    parser.add_argument('--task')
    args = parser.parse_args()
    try:
        print(json.dumps({'api':args.api, 'api_doc':documentation_for(args.run_dir,args.api,
              database_api=args.database_api,task=args.task)},ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print('API_DOCUMENTATION_FAILED: '+str(error),file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
