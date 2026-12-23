"""Protocol tests for the complete attention layer comparison."""
import unittest
import numpy as np
try:
    import torch
    import transformers
except ImportError:
    torch=None

if torch is not None:
    from validate_layer import select
    from experiment_layer import paired
    from onset_layer import all_position_intervals


@unittest.skipIf(torch is None,"GPU experiment dependencies unavailable")
class LayerEvaluationTest(unittest.TestCase):
    def test_select_validation_accuracy_before_precision_and_size(self):
        rows=dict(a=dict(hits=5,logp=-5,bytes=1000),b=dict(hits=3,logp=-1,bytes=30),
                  c=dict(hits=5,logp=-3,bytes=1000),d=dict(hits=5,logp=-3,bytes=999))
        self.assertEqual(select(rows,rows),"d")

    def test_grouped_comparison_and_wrong_to_wrong_changes(self):
        d=dict(group=np.array([0,0,1,1]),target=np.ones((4,4),int))
        ref=dict(top=np.full((4,4),2))
        pred=dict(top=np.array([[1]*4,[1]*4,[3]*4,[2]*4]),logp=np.zeros((4,4)))
        r=paired(d,ref,pred,dict(bootstrap_seed=6117,bootstrap=1000))
        self.assertEqual(r["gained"],8)
        self.assertEqual(r["changed"],12)
        self.assertEqual(r["paired_95"],[0.,1.])
        self.assertEqual(r["by_slot"],[2]*4)
        self.assertEqual(r["edit_pair_hits"],1)

    def test_dense_masks_omit_unknown_last_successor(self):
        d=dict(group=np.array([0,0,1,1]),ids=np.ones((4,128),int),
               at=np.tile([22,54,78,126],(4,1)))
        base=np.zeros((4,127,5))
        stats=base.copy()
        stats[:,[21,22,23],0]=1
        r=all_position_intervals(d,base,stats,dict(bootstrap_seed=1,bootstrap=10))
        self.assertEqual(r["all"]["n"],508)
        self.assertEqual(r["all"]["gained"],12)
        self.assertEqual(r["after_answer"]["n"],12)
        self.assertEqual(r["elsewhere"]["ring"],0)
        self.assertEqual(sum(r[k]["n"] for k in r if k!="all"),508)


if __name__=="__main__":
    unittest.main()
