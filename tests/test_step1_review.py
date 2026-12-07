import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from step1_review import completed_review, DESCRIPTION


class ReviewTraceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name) / 'session' / 'subagents'
        folder.mkdir(parents=True)
        self.meta = folder / 'agent-one.meta.json'
        self.child = folder / 'agent-one.jsonl'
        self.parent = folder / 'agent-parent.jsonl'
        self.meta.write_text(json.dumps(dict(agentType='Explore', finished=True, toolUseId='call1',
                                             description=DESCRIPTION, parentAgentId='parent')))
        self.ask = dict(type='tool_use', name='Agent', id='call1',
                        input=dict(prompt='raw', subagent_type='Explore', description=DESCRIPTION))
        self.reply = dict(type='tool_result', tool_use_id='call1', content='review')
        self.parent_events(self.ask, self.reply)
        self.child.write_text(json.dumps(dict(type='user',message=dict(content='raw'))) + '\n' +
                              json.dumps(dict(type='assistant',message=dict(content=[dict(type='text',text='review')]))))

    def parent_events(self, *parts):
        self.parent.write_text('\n'.join(json.dumps(dict(sessionId='session',message=dict(content=[c]))) for c in parts))

    def test_exact_prompt_and_completed_return(self):
        self.assertTrue(completed_review(self.meta,'raw'))
        self.assertFalse(completed_review(self.meta,'new snapshot'))
        self.parent_events(self.ask)
        self.assertFalse(completed_review(self.meta,'raw'))

    def test_verdict_in_prompt_or_description(self):
        self.ask['input']['prompt'] += ' confirm platform limitation'
        self.parent_events(self.ask,self.reply)
        self.assertFalse(completed_review(self.meta,'raw'))
        self.ask['input'].update(prompt='raw',description='confirm support')
        self.parent_events(self.ask,self.reply)
        self.assertFalse(completed_review(self.meta,'raw'))
