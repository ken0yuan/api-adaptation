"""Build a task wheel from the paired development checkouts and record its inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def checkout(path, branch):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()
    if Path(git('rev-parse', '--show-toplevel')).resolve() != path or git('branch', '--show-current') != branch:
        raise ValueError(f'{path} 必须是本批 {branch} 分支的源码仓')
    return {'path': str(path), 'branch': branch, 'commit': git('rev-parse', 'HEAD')}


def working_changes(path, revision='HEAD', *, implementation_only=False):
    names = set()
    for args in (('diff', '--name-only', '--no-renames', '--ignore-submodules=all', '-z', revision),
                 ('ls-files', '--others', '--exclude-standard', '-z')):
        raw = subprocess.check_output(['git', '-C', str(path), *args])
        names.update(os.fsdecode(name) for name in raw.split(b'\0') if name)
    changes = {}
    for name in sorted(names):
        if implementation_only and name.split('/', 1)[0] in ('test', 'tests'):
            continue
        file = path / name
        if file.is_symlink():
            changes[name] = {'symlink': os.readlink(file)}
        elif not file.is_dir():
            changes[name] = file_digest(file) if file.exists() else None
    return changes


def implementation_digest(repo):
    changes = working_changes(Path(repo['path']), repo['commit'], implementation_only=True)
    return hashlib.sha256(json.dumps(changes, sort_keys=True).encode()).hexdigest()


def loop_root(run):
    root = next((p.parent.parent for p in run.parents if p.name == 'run_data' and p.parent.name == 'data'), None)
    if root is None:
        raise ValueError('需要 AI_LOOP 的 data/run_data/<run-id>')
    return root


def build(run, output=None):
    run = run.resolve()
    sys.path.insert(0, str(loop_root(run) / 'scripts'))
    from pr_tracking import file_lock
    with file_lock(run / '.op-plugin-build.lock', wait=True):
        return build_locked(run, output)


def build_locked(run, output):
    from op_plugin_build_diff import capture, cleanup_pending
    root = loop_root(run)
    if output is not None:  # Support older invocations that requested a separate receipt.
        output = output.resolve()
        if not output.is_relative_to(run) or output.exists():
            raise ValueError('构建记录须使用本批运行目录中的新路径')
        output.parent.mkdir(parents=True, exist_ok=True)
    basic = json.loads((run / 'basic_information.json').read_bytes())
    adapt = json.loads((run / 'adapt-information.json').read_bytes())
    branch = adapt['development-branch']
    source = (root / basic['torch_npu_latest_source']).resolve()
    plugin = (root / basic['op_plugin_source']).resolve()
    if not branch or plugin != (source / 'third_party/op-plugin').resolve():
        raise ValueError('op_plugin_source 与 torch_npu 本次实际构建的 third_party/op-plugin 不一致')
    repos = {'torchnpu': checkout(source, branch), 'opplugin': checkout(plugin, branch)}
    cleanup_pending(run, plugin, rebuilding=True)
    prebuild_digest = implementation_digest(repos['opplugin'])
    if output is not None:
        changes = {name: working_changes(Path(repo['path'])) for name, repo in repos.items()}
    python = root / basic['python']  # Keep the venv executable, including its symlink.
    with TemporaryDirectory() as tmp:
        if (source / 'setup.py').is_file():
            command = [str(python), 'setup.py', 'build', 'bdist_wheel', '--dist-dir', tmp]
        else:
            command = [str(python), '-m', 'pip', 'wheel', '--no-build-isolation', '--no-deps',
                       '--no-cache-dir', '--wheel-dir', tmp, '.']
        head = repos['opplugin']['commit']
        base = adapt.get('git-control', {}).get('op-plugin-commit', head)
        with capture(run, plugin, branch, head, base) as source_diff:
            subprocess.run(command, cwd=source, stdout=sys.stderr, check=True)
        products = list(Path(tmp).glob('torch_npu-*.whl'))
        if len(products) != 1:
            raise ValueError('本次构建须生成一个 torch_npu wheel')
        if checkout(source, branch) != repos['torchnpu'] or checkout(plugin, branch) != repos['opplugin']:
            raise ValueError('构建期间源码分支或提交发生变化，请重新构建')
        repos['opplugin']['prebuild_implementation_sha256'] = prebuild_digest
        # Code generation can change the working tree during a successful build.
        for repo in repos.values():
            repo['implementation_sha256'] = implementation_digest(repo)
        sources = {name: {key: repo[key] for key in ('commit', 'implementation_sha256')}
                   for name, repo in repos.items()}
        repos['opplugin']['source_diff'] = source_diff
        sources['opplugin']['source_diff'] = source_diff
        sources['opplugin']['prebuild_implementation_sha256'] = prebuild_digest
        archive = subprocess.check_output([str(python), str(root / 'scripts/task_torchnpu_wheel.py'),
                                           '--basic-information', str(run / 'basic_information.json'),
                                           '--built-wheel', str(products[0]), '--sources', json.dumps(sources)], text=True)
        wheel = Path(archive.strip()).resolve(strict=True)
    if output is not None:
        receipt = {'repositories': repos, 'working_changes': changes, 'wheel': str(wheel), 'sha256': wheel.parent.name}
        with output.open('x', encoding='utf-8') as stream:
            json.dump(receipt, stream, ensure_ascii=False, indent=2)
    return str(wheel)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        print(build(args.run_dir, args.output))
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Step 3 构建失败：{error}\n')

