import unittest
import pandas as pd
from src.splits import folds, partitions
class TestSplits(unittest.TestCase):
    def test_overlap(self):
        b=pd.DataFrame([(m,p,i) for m,p in [('A','2013B'),('B','2013J'),('A','2014B'),('C','2014J')] for i in range({'2013B':0,'2013J':20,'2014B':40,'2014J':60}[p],{'2013B':0,'2013J':20,'2014B':40,'2014J':60}[p]+35)],columns=['code_module','code_presentation','id_student'])
        for protocol in ['module','presentation','forward_sibling','forward_new_module']:
            fs=list(folds(b,protocol)); self.assertTrue(fs)
            for _,s,t in fs:
                self.assertFalse(set(b.id_student.iloc[s]) & set(b.id_student.iloc[t]))
                if protocol.startswith('forward'): self.assertLess(max(b.code_presentation.iloc[s])[:4],min(b.code_presentation.iloc[t])[:4])
                parts=partitions(b,s); self.assertEqual(set().union(*map(set,parts.values())),set(s))
if __name__=='__main__': unittest.main()
