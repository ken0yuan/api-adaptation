import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest
import venv
import zipfile
from ctypes import CDLL

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / 'scripts'))
from build_step3_wheel import build
sys.path.insert(0, str(SKILL.parent/'AI_LOOP/scripts'))
from op_plugin_build_diff import capture, prepare, saved_trees
from publish_pr import PublishError, tested_plugin_source


class PairedWheelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / 'data/run_data/batch'
        self.run.mkdir(parents=True)
        self.source = self.root / 'torch_npu'
        self.plugin = self.source / 'third_party/op-plugin'
        self.plugin.mkdir(parents=True)
        for repo in (self.plugin, self.source):
            self.git(repo, 'init', '-q', '-b', 'adapt-test')
            self.git(repo, '-c', 'user.email=test@invalid', '-c', 'user.name=Test', '-c', 'commit.gpgsign=false',
                     'commit', '--allow-empty', '-qm', 'baseline')
        self.basic = self.run / 'basic_information.json'
        self.basic.write_text(json.dumps(dict(torch_npu_latest_source='torch_npu',
            op_plugin_source='torch_npu/third_party/op-plugin', python=sys.executable,
            python_version=platform.python_version(), chip_type='test', architecture=platform.machine(), os='linux',
            preparation_config={'wheel_profiles':[{'architecture':platform.machine(),'os':'linux','glibc':'2.28'}]})))
        (self.run / 'adapt-information.json').write_text(json.dumps({'development-branch':'adapt-test'}))
        self.receipt = self.run / 'attempt/build.json'

    def git(self, repo, *args):
        return subprocess.check_output(['git', '-C', str(repo), *args], stderr=subprocess.PIPE)

    def test_cleanup_preserves_later_edits_and_staged_changes(self):
        path = self.plugin / 'ops.yaml'
        path.write_text('authored\n')
        head = self.git(self.plugin, 'rev-parse', 'HEAD').decode().strip()
        with capture(self.run, self.plugin, 'adapt-test', head, head):
            path.write_text('authored\ngenerated\n')
        path.write_text('a later edit\ngenerated\n')
        with self.assertRaisesRegex(ValueError, 'ops.yaml'):
            prepare(self.run)
        self.assertEqual(path.read_text(), 'a later edit\ngenerated\n')
        path.write_text('authored\ngenerated\n')
        self.git(self.plugin, 'add', 'ops.yaml')
        with self.assertRaisesRegex(ValueError, '暂存区'):
            prepare(self.run)
        self.assertEqual(self.git(self.plugin, 'show', ':ops.yaml'), path.read_bytes())
        self.git(self.plugin, 'restore', '--staged', 'ops.yaml')
        prepare(self.run)
        prepare(self.run)
        self.assertEqual(path.read_text(), 'authored\n')

    def test_wrong_branch_or_plugin_path_blocks_build(self):
        self.git(self.plugin, 'switch', '-qc', 'other')
        with self.assertRaisesRegex(ValueError, 'adapt-test'):
            build(self.run, self.receipt)
        basic = json.loads(self.basic.read_bytes())
        basic['op_plugin_source'] = str(self.source)
        self.basic.write_text(json.dumps(basic))
        with self.assertRaisesRegex(ValueError, 'third_party/op-plugin'):
            build(self.run, self.receipt)
        self.assertNotIn('last-torchnpu-wheel', json.loads(self.basic.read_bytes()))

    def test_rebuild_keeps_workspace_when_api_edits_generated_lines(self):
        source = self.plugin/'ops.h'
        source.write_text('api_a\napi_b\n')
        head = self.git(self.plugin, 'rev-parse', 'HEAD').decode().strip()
        output = self.plugin/'generated.c'
        with capture(self.run, self.plugin, 'adapt-test', head, head):
            source.write_text('api_a\ngenerated\napi_b\n')
            output.write_text('previous build')
        source.write_text('api_a\nchanged generated line\napi_b\n')
        state = self.run/'opplugin/pending-build.json'
        prior = state.read_bytes()
        with self.assertRaisesRegex(ValueError, '重叠.*ops.h'):
            build(self.run)
        self.assertEqual(source.read_text(), 'api_a\nchanged generated line\napi_b\n')
        self.assertEqual(output.read_text(), 'previous build')
        self.assertEqual(state.read_bytes(), prior)
        self.assertEqual(len(list((self.run/'opplugin/build-diffs').glob('*/source.patch'))), 1)

    def test_two_apis_edit_one_header_across_builds(self):
        shutil.copytree(SKILL.parent/'AI_LOOP/scripts', self.root/'scripts', ignore=shutil.ignore_patterns('__pycache__'))
        header = self.plugin/'ops.h'
        baseline = '#define API_A 0\n#define API_B 0\n'
        first = baseline.replace('API_A 0', 'API_A 10')
        second = first.replace('API_B 0', 'API_B 20')
        header.write_text(baseline)
        self.git(self.plugin, 'add', 'ops.h')
        commit = ['-c', 'user.name=Test', '-c', 'user.email=test@invalid', '-c', 'commit.gpgsign=false', 'commit', '-qm']
        self.git(self.plugin, *commit, 'baseline')
        base = self.git(self.plugin, 'rev-parse', 'HEAD').decode().strip()
        (self.run/'adapt-information.json').write_text(json.dumps({'development-branch':'adapt-test',
            'git-control':{'op-plugin-commit':base}, 'task-branches':['adapt-api_a', 'adapt-api_b']}))
        (self.source/'torch_npu').mkdir()
        (self.source/'torch_npu/__init__.py').touch()
        (self.source/'setup.py').write_text("""
from pathlib import Path
from setuptools import Extension, setup
plugin = Path('third_party/op-plugin')
header = plugin/'ops.h'
code = plugin/'generated.c'
assert 'GENERATED' not in header.read_text() and not code.exists()
header.write_text(header.read_text().replace('#define API_B', '// GENERATED\\n#define API_B'))
code.write_text('#include "ops.h"\\nint api_a(void){return API_A;}\\nint api_b(void){return API_B;}')
setup(name='torch_npu', version='1.0', packages=['torch_npu'], options={'build_ext':{'force':True}},
      ext_modules=[Extension('torch_npu._ops',[str(code)])])
""")
        cmd = [sys.executable, str(SKILL/'scripts/build_step3_wheel.py'), '--run-dir', str(self.run)]

        def build_and_check(attempt, values):
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with zipfile.ZipFile(result.stdout.strip()) as wheel:
                lib = wheel.extract(next(n for n in wheel.namelist() if n.endswith('.so')), self.root/attempt)
            binary = CDLL(lib)
            self.assertEqual((binary.api_a(), binary.api_b()), values)
            info = json.loads(self.basic.read_bytes())['last-torchnpu-wheel-sources']['opplugin']['source_diff']
            return self.run/info['path']

        header.write_text(first)
        patch_a = build_and_check('first', (10, 0))
        saved_a = patch_a.read_bytes()
        self.assertIn(b'+#define API_A 10', saved_a)
        self.assertNotIn(b'+#define API_B 20', saved_a)
        self.assertIn('// GENERATED', header.read_text())
        self.assertTrue((self.plugin/'generated.c').exists())
        header.write_text(header.read_text().replace('API_B 0', 'API_B 20'))
        patch_ab = build_and_check('second', (10, 20))
        self.assertNotEqual(patch_a, patch_ab)
        self.assertEqual(patch_a.read_bytes(), saved_a)
        self.assertEqual(header.read_text().count('// GENERATED'), 1)
        self.assertEqual(prepare(self.run), patch_ab)
        self.assertEqual(header.read_text(), second)
        self.assertFalse((self.plugin/'generated.c').exists())
        self.git(self.plugin, 'add', '-A')
        self.git(self.plugin, *commit, 'adapt both APIs')
        self.assertEqual(self.git(self.plugin, 'diff', '--name-only', base, 'HEAD'), b'ops.h\n')
        self.assertEqual(self.git(self.plugin, 'show', 'HEAD:ops.h'), second.encode())
        self.assertEqual(patch_ab.read_bytes(), self.git(self.plugin, 'diff', '--binary', '--full-index', base, 'HEAD'))
        self.assertEqual(self.git(self.plugin, 'status', '--porcelain'), b'')

    def test_build_failure_preserves_last_wheel(self):
        basic = json.loads(self.basic.read_bytes())
        basic['last-torchnpu-wheel'] = 'previous.whl'
        self.basic.write_text(json.dumps(basic))
        ops = self.plugin/'ops.yaml'
        ops.write_text('authored\n')
        (self.source/'setup.py').write_text(
            "from pathlib import Path\np=Path('third_party/op-plugin/ops.yaml')\n"
            "p.write_text(p.read_text() + 'generated\\n')\nraise SystemExit(2)")
        for _ in range(2):
            with self.assertRaises(subprocess.CalledProcessError):
                build(self.run, self.receipt)
            self.assertEqual(ops.read_text(), 'authored\ngenerated\n')
        prepare(self.run)
        self.assertEqual(ops.read_text(), 'authored\n')
        self.assertFalse(self.receipt.exists())
        self.assertEqual(json.loads(self.basic.read_bytes()), basic)

    def test_build_uses_uncommitted_files_from_both_repositories(self):
        # Exercise both CLIs, including AI_LOOP's real archive and wheel validation.
        shutil.copytree(SKILL.parent/'AI_LOOP/scripts', self.root/'scripts', ignore=shutil.ignore_patterns('__pycache__'))
        ops = self.plugin/'ops.yaml'
        ops.write_text('implementation: old\n')
        self.git(self.plugin, 'add', 'ops.yaml')
        self.git(self.plugin, '-c', 'user.name=Test', '-c', 'user.email=test@invalid', '-c', 'commit.gpgsign=false',
                 'commit', '-qm', 'base operator')
        base = self.git(self.plugin, 'rev-parse', 'HEAD').decode().strip()
        (self.run/'adapt-information.json').write_text(json.dumps({'development-branch':'adapt-test',
            'git-control':{'op-plugin-commit':base}}))
        ops.write_text('implementation: adapted\n')
        (self.plugin/'kernel.c').write_text('int kernel(void) { return 19; }')
        (self.source/'wrapper.c').write_text("""
#include <Python.h>
extern int kernel(void);
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_fixture", NULL, -1, NULL};
PyMODINIT_FUNC PyInit__fixture(void) {
    PyObject *m = PyModule_Create(&module);
    if (m) PyModule_AddIntConstant(m, "VALUE", 23 + kernel());
    return m;
}
""")
        package = self.source/'torch_npu'
        package.mkdir()
        (package/'__init__.py').write_text('from ._fixture import VALUE\n')
        (self.source/'setup.py').write_text("""
from setuptools import Extension, setup
from pathlib import Path
plugin = Path('third_party/op-plugin')
ops = plugin / 'ops.yaml'
ops.write_text(ops.read_text() + 'generated: true\\n')
(plugin / 'GeneratedKernel.cpp').write_text('// generated\\n')
setup(name='torch_npu', version='1.0', packages=['torch_npu'],
      ext_modules=[Extension('torch_npu._fixture', ['wrapper.c','third_party/op-plugin/kernel.c'])])
""")
        environment = self.root/'venv'
        venv.EnvBuilder(system_site_packages=True).create(environment)
        python = str(environment/'bin/python')
        basic = json.loads(self.basic.read_bytes())
        self.basic.write_text(json.dumps(dict(basic, python=python)))
        cmd = [python, str(SKILL/'scripts/build_step3_wheel.py'), '--run-dir', str(self.run)]
        wheel = Path(subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip())
        self.assertFalse(self.receipt.exists())
        sources = json.loads(self.basic.read_bytes())['last-torchnpu-wheel-sources']
        self.assertEqual(set(sources), {'torchnpu', 'opplugin'})
        self.assertEqual(wheel, self.root/json.loads(self.basic.read_bytes())['last-torchnpu-wheel'])
        subprocess.run([python,'-m','pip','install','--disable-pip-version-check','--no-index','--no-deps',
                        '--ignore-installed',str(wheel)], cwd=self.run,check=True,capture_output=True)
        probe = ("import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); import torch_npu; "
                 "assert Path(torch_npu.__file__).is_relative_to(sys.prefix); "
                 "from run_npu_unittest import installed_wheel_sha; "
                 "assert torch_npu.VALUE == 42; assert installed_wheel_sha(torch_npu) == sys.argv[2]")
        subprocess.run([python,'-Ic',probe,str(SKILL/'scripts'),wheel.parent.name],
                       cwd=self.run, check=True)
        results = self.run/'api-loop/result.json'
        results.parent.mkdir()
        results.write_text(json.dumps({'results':[{'api':'foo','status':'待适配','next_step':'step2'}]}))
        (self.run/'design.md').write_text('implement foo')
        (self.source/'test').mkdir()
        filename = 'test/test_foo.py'
        (self.source/filename).write_text('import torch_npu\nassert torch_npu.VALUE == 42\n')
        handoff = [python, str(SKILL/'scripts/npu_handoff.py')]
        def call(*args, check=True):
            return subprocess.run([*handoff,*map(str,args)],cwd=self.run,check=check,
                                  text=True,capture_output=True)
        call('design','--results',results,'--api','foo','--design','design.md')
        snap = self.receipt.parent/'snapshot.json'
        snapshot = ['snapshot','--source',self.source,'--results',results,'--api','foo',
                    '--test-file',filename,'--output',snap]
        call(*snapshot)
        saved = json.loads(snap.read_bytes())
        self.assertEqual(saved['build']['sha256'], wheel.parent.name)
        self.assertEqual(saved['build']['repositories']['opplugin']['commit'], sources['opplugin']['commit'])
        report, log = snap.parent/'report.md', snap.parent/'test.log'
        report.write_text('fixture')
        log.write_text('fixture')
        folder = snap.parent/'unittest'/filename
        folder.mkdir(parents=True)
        counts = dict(tests=1, failures=0, errors=0, skipped=0)
        (folder/'junit.xml').write_text('<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0"/></testsuites>')
        item = dict(file_hashes=saved['files'], selected_files=[filename], junit_generated=True,
                    junit=counts, test_exit_code=0, wheel_sha256='different-build')
        record = ['record','--source',self.source,'--results',results,'--snapshot',snap,'--report',report,
                  '--log',log,'--execution','pass','--require-junit']
        path = folder/'execution-result.json'
        path.write_text(json.dumps(item))
        self.assertIn('wheel',call(*record,check=False).stderr)
        path.write_text(json.dumps(dict(item, wheel_sha256=wheel.parent.name)))
        call(*record)
        self.assertEqual(json.loads(results.read_bytes())['results'][0]['execution'],'pass')
        source_diff = sources['opplugin']['source_diff']
        self.assertEqual(tested_plugin_source(self.run, json.loads(self.basic.read_bytes())), source_diff)
        source_patch = (self.run / source_diff['path']).read_text()
        self.assertIn('+implementation: adapted', source_patch)
        self.assertIn('kernel.c', source_patch)
        self.assertNotIn('generated', source_patch)
        self.assertEqual(ops.read_text(), 'implementation: adapted\ngenerated: true\n')
        cleanup = [python, str(self.root/'scripts/op_plugin_build_diff.py'), '--run-dir', str(self.run)]
        subprocess.run(cleanup, check=True)
        subprocess.run(cleanup, check=True)
        self.assertFalse((self.plugin/'GeneratedKernel.cpp').exists())
        self.git(self.plugin, 'add', '-A')
        self.git(self.plugin, '-c', 'user.name=Test', '-c', 'user.email=test@invalid', '-c', 'commit.gpgsign=false',
                 'commit', '-qm', 'adapt operator')
        self.assertEqual(self.git(self.plugin, 'show', 'HEAD:ops.yaml'), b'implementation: adapted\n')
        self.assertEqual(self.git(self.plugin, 'diff', '--name-only', base, 'HEAD').splitlines(),
                         [b'kernel.c', b'ops.yaml'])
        verified, _ = saved_trees(self.plugin, self.run, source_diff)
        self.assertEqual(self.git(self.plugin, 'rev-parse', 'HEAD^{tree}').decode().strip(), verified)
        call(*snapshot[:-1], self.run/'after-clean/snapshot.json')
        # A second build with the same version must not accept the first installed wheel.
        kernel = self.plugin/'kernel.c'
        kernel.write_text('int kernel(void) { return 70; }')
        stale = [*snapshot[:-1], self.run/'stale/snapshot.json']
        self.assertIn('opplugin 源码在构建后有变化',call(*stale,check=False).stderr)
        future = kernel.stat().st_mtime + 5
        os.utime(kernel, (future, future))
        next_receipt = self.run/'next/build.json'
        updated = Path(subprocess.check_output([*cmd, '--output', str(next_receipt)],text=True,stderr=subprocess.DEVNULL).strip())
        self.assertEqual(updated.name, wheel.name)
        self.assertNotEqual(updated.parent, wheel.parent)
        with self.assertRaisesRegex(PublishError, 'NPU 复测记录'):
            tested_plugin_source(self.run, json.loads(self.basic.read_bytes()))
        retry = [*snapshot[:-1],self.run/'next/snapshot.json']
        self.assertIn('加载的 torch_npu',call(*retry,check=False).stderr)
        self.assertIn('加载的 torch_npu',call(*retry,'--build-record',next_receipt,check=False).stderr)

