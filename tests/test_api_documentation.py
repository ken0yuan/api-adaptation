import hashlib
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0, str(SCRIPTS))
from api_documentation import documentation_for
import prepare_testcase_handoff as handoff
import testcase_batch_handoff as batch


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.path = self.run/'api-docs/2.15/torch.Tensor.add.html'
        self.path.parent.mkdir(parents=True)
        self.path.write_text('<html>Tensor.add reference</html>', encoding='utf-8')
        self.manifest = self.path.parent/'manifest.json'
        self.record = {'docs_version':'2.15', 'apis':{'Tensor.add':{
            'path':self.path.relative_to(self.run).as_posix(),
            'sha256':hashlib.sha256(self.path.read_bytes()).hexdigest(),
            'url':'https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.add.html#torch.Tensor.add'}}}
        self.manifest.write_text(json.dumps(self.record), encoding='utf-8')
        self.basic = self.run/'basic_information.json'
        self.basic.write_text(json.dumps({'venv':'data/venv/torch-2.15.0/python-3.11.17'}), encoding='utf-8')
        self.state = self.run/'adapt-information.json'
        self.mapping = {'Tensor.add':self.path.relative_to(self.run).as_posix()}
        self.state.write_text(json.dumps({'api-docs':self.mapping}), encoding='utf-8')
        self.database = self.run/'api.sqlite3'
        with closing(sqlite3.connect(self.database)) as c, c:
            c.execute('CREATE TABLE "API支持数据_2.15" ("API名称" TEXT PRIMARY KEY,"是否支持" TEXT,"是否对外" TEXT,"适配策略" TEXT,"API适配分类" TEXT,"API真正名字" TEXT)')
            c.execute('INSERT INTO "API支持数据_2.15" VALUES (?,?,?,?,?,?)',('Tensor.add','支持','是','补充testcase','算子类API',None))

    def test_resolver_returns_verified_absolute_document(self):
        result = documentation_for(self.run,'torch.Tensor.add')
        self.assertEqual(result['path'],str(self.path.resolve()))
        self.assertEqual(result['version'],'2.15')
        self.assertEqual(result['sha256'],self.record['apis']['Tensor.add']['sha256'])

    def test_existing_alias_task_can_keep_its_exact_mapping_key(self):
        state={'api-docs':{'torch.old_entry':self.mapping['Tensor.add']}}
        self.state.write_text(json.dumps(state),encoding='utf-8')
        self.record['apis']['torch.old_entry']=self.record['apis']['Tensor.add']
        self.manifest.write_text(json.dumps(self.record),encoding='utf-8')
        result=documentation_for(self.run,'torch.old_entry',database_api='Tensor.add',task='adapt-torch.old_entry')
        self.assertEqual(result['path'],str(self.path.resolve()))

    def test_historical_task_without_mapping_still_supports_source_only(self):
        self.state.write_text('{}',encoding='utf-8')
        self.assertIsNone(documentation_for(self.run,'Tensor.add'))
        self.state.unlink()
        self.assertIsNone(documentation_for(self.run,'Tensor.add'))

    def test_declared_mapping_missing_for_selected_api_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'no API document mapping'):
            documentation_for(self.run,'torch.abs')

    def test_tampered_html_is_rejected(self):
        self.path.write_text('<html>wrong API</html>',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'SHA256 mismatch'):
            documentation_for(self.run,'Tensor.add')

    def test_wrong_version_missing_file_and_outside_path_are_rejected(self):
        for path in ['api-docs/main/torch.Tensor.add.html','api-docs/2.15/missing.html','../other.html']:
            with self.subTest(path=path):
                self.state.write_text(json.dumps({'api-docs':{'Tensor.add':path}}),encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'missing or outside'):
                    documentation_for(self.run,'Tensor.add')

    def test_manifest_url_version_mismatch_is_rejected(self):
        self.record['apis']['Tensor.add']['url']=self.record['apis']['Tensor.add']['url'].replace('/2.15/','/main/')
        self.manifest.write_text(json.dumps(self.record),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'URL differs'):
            documentation_for(self.run,'Tensor.add')

    def test_generator_prepare_retains_document_metadata(self):
        item=handoff.prepare(self.database,'Tensor.add','adapt-Tensor.add',table='API支持数据_2.15',run_dir=self.run)
        self.assertEqual(item['api_doc'],documentation_for(self.run,'Tensor.add'))

    def test_received_generator_input_cannot_drop_or_replace_document(self):
        selected=[('adapt-Tensor.add',{'api':'Tensor.add'})]
        item=handoff.prepare(self.database,'Tensor.add','adapt-Tensor.add',table='API支持数据_2.15',run_dir=self.run)
        batch.verify(selected,[item],self.run)
        for doc in [None,dict(item['api_doc'],path='/wrong/file.html')]:
            with self.subTest(doc=doc),self.assertRaisesRegex(ValueError,'文档缺失或'):
                batch.verify(selected,[dict(item,api_doc=doc)],self.run)

    def test_batch_cli_writes_and_verifies_same_document(self):
        plan={'step1':{'agentname':'api-adaptation','task-branches':['adapt-Tensor.add']}}
        self.state.write_text(json.dumps({'api-docs':self.mapping,'adapt-plan':plan}),encoding='utf-8')
        (self.run/'api-loop').mkdir()
        (self.run/'api-loop/result.json').write_text(json.dumps({'results':[{'api':'Tensor.add','next_step':'step0.1','generator_category':'计算类'}]}),encoding='utf-8')
        output=self.run/'generator-input.json'
        command=[sys.executable,'-X','utf8','-B',str(SCRIPTS/'testcase_batch_handoff.py'),'--run-dir',str(self.run),'--plan-step','step1']
        result=subprocess.run(command+['--database',str(self.database),'--write',str(output)],capture_output=True,text=True,encoding='utf-8')
        self.assertEqual(result.returncode,0,result.stderr)
        actual=json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(actual[0]['api_doc']['path'],str(self.path.resolve()))
        result=subprocess.run(command+['--received',str(output)],capture_output=True,text=True,encoding='utf-8')
        self.assertEqual(result.returncode,0,result.stderr)
        actual[0].pop('api_doc')
        output.write_text(json.dumps(actual),encoding='utf-8')
        result=subprocess.run(command+['--received',str(output)],capture_output=True,text=True,encoding='utf-8')
        self.assertNotEqual(result.returncode,0)


if __name__ == '__main__':
    unittest.main()
