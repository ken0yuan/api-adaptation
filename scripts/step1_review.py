"""Prepare one neutral Step 1 prompt and verify its completed Claude Code Explore call."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3

from adaptation_target import strategy_table
from npu_handoff import evidence_path, file_hash, load
from prepare_testcase_handoff import representative

SKILL = Path(__file__).resolve().parents[1] / 'subskill/review-torch-npu-api-ut/SKILL.md'
DESCRIPTION = '审核单个 API 的测试用例'


def make_prompt(entry, run):
    basic = load(run / 'basic_information.json')
    npu = entry['device_validation']['npu']
    snapshot = evidence_path(run, npu['snapshot'])
    snap = load(snapshot)
    root = run.parents[2] if run.parent.name == 'run_data' else run
    source = Path(snap.get('source') or root / basic['torch_npu_latest_source']).resolve()
    api = entry['api']
    if snap.get('api') != api:
        raise ValueError('测试快照的 API 不符')
    adapt = load(run / 'adapt-information.json') if (run / 'adapt-information.json').is_file() else {}
    doc = (adapt.get('api-docs') or {}).get(entry.get('database_api') or api)
    category = entry.get('generator_category')
    inputs = run / 'api-loop/generator-input.json'
    if inputs.is_file() and (not category or not doc):
        info = next((x for x in load(inputs) if x['api'] == api), {})
        category = category or info.get('generator_category')
        doc = doc or (info.get('api_doc') or {}).get('path')
    classes = []
    origin = entry.get('classification_source') or {}
    if origin.get('database'):
        with closing(sqlite3.connect(Path(origin['database']).resolve().as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            row = representative(db, entry.get('database_api') or api, strategy_table(origin.get('table')))
            classes = [row[k] or '未提供' for k in ('分类', '细分模块', '细分场景') if k in row.keys()]
    material = {
        'API': api, '生成类别': category or '未提供', '三级分类': classes or '未提供',
        '版本': basic.get('pytorch_version'), '设备': basic.get('chip_type'), 'CANN': basic.get('cann_version'),
        'PyTorch 源码': str((root / basic['pytorch_source']).resolve()), 'torch_npu 源码': str(source),
        '官方文档': str((run / doc).resolve()) if doc else '未提供',
        '测试及 helper': [str(source / p) for p in snap['test_files'] + snap.get('extra_paths', [])],
        '原始日志': str(evidence_path(run, npu['log'])) if npu.get('log') else '未提供',
        'JUnit': [str(evidence_path(run, v['xml'])) for v in npu.get('unittest_files', {}).values()],
        '测试快照 SHA256': file_hash(snapshot),
    }
    return (f'读取并执行 {SKILL}。仅查下列材料及其引用的源码。先从文档和源码列出应测用法，再对照测试和实际执行分支。'
            '分别说明场景覆盖和断言是否成立，给出漏项、证据位置和最小补测建议。\n'
            + json.dumps(material, ensure_ascii=False, indent=2))


def events(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # The active session can still be appending its last line.


def completed_review(meta_path, prompt):
    meta = load(meta_path)
    if (meta.get('agentType') != 'Explore' or meta.get('finished') is not True
            or meta.get('description') != DESCRIPTION):
        return False
    child = meta_path.with_name(meta_path.name.replace('.meta.json', '.jsonl'))
    session = meta_path.parent.parent
    parent_id = meta.get('parentAgentId')
    parent = meta_path.parent / f'agent-{parent_id}.jsonl' if parent_id else session.with_suffix('.jsonl')
    if not child.is_file() or not parent.is_file():
        return False
    rows = events(child)
    first = next((v for v in rows if v.get('type') == 'user'), {})
    if first.get('message', {}).get('content') != prompt:
        return False
    # Agent's final reply and the matching tool return must both exist.
    last = None
    for v in rows:
        if v.get('type') == 'assistant':
            last = v.get('message', {}).get('content', [])
    if not last or not any(c.get('type') == 'text' and c.get('text', '').strip() for c in last):
        return False
    call_id = meta['toolUseId']
    matched = False
    for v in events(parent):
        if v.get('sessionId') != session.name:
            continue
        content = v.get('message', {}).get('content', [])
        for c in content if isinstance(content, list) else []:
            if c.get('type') == 'tool_use' and c.get('id') == call_id:
                args = c.get('input', {})
                matched = (c.get('name') in ('Agent', 'Task') and args.get('subagent_type') == 'Explore'
                           and args.get('prompt') == prompt and args.get('description') == DESCRIPTION
                           and not args.get('resume') and not args.get('fork_context'))
            if matched and c.get('type') == 'tool_result' and c.get('tool_use_id') == call_id:
                return not c.get('is_error', False)
    return False


def has_review(entry, run):
    snapshot = evidence_path(run, entry['device_validation']['npu']['snapshot'])
    projects = Path(os.environ.get('CLAUDE_CONFIG_DIR') or Path.home() / '.claude') / 'projects'
    prompt = make_prompt(entry, run)
    for meta in projects.glob('*/*/subagents/*.meta.json'):
        if meta.stat().st_mtime_ns >= snapshot.stat().st_mtime_ns:
            try:
                if completed_review(meta, prompt):
                    return True
            except (FileNotFoundError, json.JSONDecodeError):
                continue
    return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--api', required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    entry = next(x for x in load(run/'api-loop/result.json')['results'] if x['api'] == args.api)
    print(make_prompt(entry, run))
