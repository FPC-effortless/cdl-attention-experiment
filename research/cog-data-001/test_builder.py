import unittest
from build import normalize, keys, partition, digest, norm, reserved_keys

def m(r,c): return {'role':r,'content':c}
class Tests(unittest.TestCase):
    def test_text(self):
        p=normalize({'text':'A document with sufficient content for an offline test.'},'text')
        self.assertEqual(keys(p),[digest(norm(p['text']))])
    def test_chat(self):
        p=normalize({'conversations':[m('user','A question'),m('assistant','Answer')]},'chat')
        self.assertEqual(keys(p),[digest('a question')])
    def test_preference(self):
        p=normalize({'chosen':[m('user','A question'),m('assistant','Good')],'rejected':[m('user','A question'),m('assistant','Bad')]},'preference')
        self.assertEqual(len(p['prompt']),1)
        self.assertEqual(partition(p),partition({'messages':[m('user','A question')]}))
    def test_bad_pair(self):
        with self.assertRaises(ValueError): normalize({'chosen':[m('user','a'),m('assistant','Good')],'rejected':[m('user','b'),m('assistant','Bad')]},'preference')
    def test_mmlu(self):
        p=normalize({'question':'Q','choices':['a','b'],'answer':1},'mmlu')
        self.assertEqual(p['messages'][-1]['content'],'B'); self.assertIn(digest('q'),keys(p))
    def test_rollout(self):
        p=normalize({'conversations':[m('user','Q'),m('assistant','')],'gt':['1']},'rollout')
        self.assertFalse(p['reward_verified']); self.assertEqual(p['reward_metadata']['gt'],['1'])
    def test_gsm(self):
        p=normalize({'question':'Q','answer':'A'},'gsm8k'); self.assertEqual(p['messages'][-1]['content'],'A')
    def test_reject_empty_chat(self):
        with self.assertRaises(ValueError): normalize({'messages':[m('user','Q'),m('assistant','')]},'chat')
    def test_protect_unanswered_chat(self):
        row={'messages':[m('user','Protected question')]}
        with self.assertRaises(ValueError): normalize(row,'chat')
        self.assertEqual(reserved_keys(row,'chat'),[digest('protected question')])
    def test_protect_multiturn_chat(self):
        row={'messages':[m('user','First'),m('assistant','Response'),m('user','Second')]}
        self.assertEqual(set(reserved_keys(row,'chat')),{digest('first'),digest('second')})
    def test_protect_missing_prompt_fails_closed(self):
        with self.assertRaises(ValueError): reserved_keys({'messages':[m('assistant','Answer')]},'chat')
        with self.assertRaises(ValueError): reserved_keys({'messages':[m('user',' ')]},'chat')
    def test_protect_question_without_answer(self):
        self.assertEqual(reserved_keys({'question':'Math question'},'gsm8k'),[digest('math question')])
        self.assertEqual(set(reserved_keys({'question':'Q','choices':['a','b']},'mmlu')),{digest('q'),digest(norm('Q\nA. a\nB. b'))})
if __name__=='__main__': unittest.main()
