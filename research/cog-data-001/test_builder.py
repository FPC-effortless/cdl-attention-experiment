import unittest
from build import normalize, keys, partition, digest, norm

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
if __name__=='__main__': unittest.main()
