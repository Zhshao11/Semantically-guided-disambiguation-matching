import importlib.util
import unittest
import numpy as np

from sdgm.fhreg_metric_recalculation import aggregate,cleaned,errors,score


class MetricRulesTest(unittest.TestCase):
    def setUp(self):self.gt=np.eye(3)

    def test_strict_three_and_target_dedup(self):
        x=np.array([[0.,0],[1,0],[2,0],[3,0]])
        y=np.array([[0.,0],[0,0],[2,3],[3,0]])
        s=score(x,y,x,y,self.gt,True)
        self.assertEqual(s['correct_lt3'],3)  # exact3 excluded
        self.assertEqual(s['released_NCM'],2)  # duplicate target removed
        self.assertFalse(s['released_SR3']);self.assertEqual(s['released_RMSE_px'],5)

    def test_less_than_three_correct_keeps_NCM(self):
        x=np.array([[0.,0],[10,0],[20,0]])
        y=x+np.array([[0,0],[0,1],[0,9]])
        s=score(x,y,x,y,self.gt,True)
        self.assertEqual(s['released_NCM'],2);self.assertEqual(s['released_RMSE_px'],5)
        self.assertFalse(s['released_SR3'])

    def test_pooled_point_rmse_not_macro_pair_rmse(self):
        x=np.array([[0.,0],[10,0],[20,0]])
        a=score(x,x,x,x,self.gt,True)
        b=score(x,x,x[:1],x[:1]+[20,0],self.gt,True)
        r=aggregate([a,b]);self.assertAlmostEqual(r['paper_RMSE_clipped_pooled_px'],2.5)
        self.assertAlmostEqual(r['paper_precision_percent'],75)
        self.assertAlmostEqual(r['paper_recall_percent'],50)

    def test_empty_failure_preserves_image_denominator(self):
        x=np.array([[0.,0],[10,0],[20,0]])
        a=score(x,x,x,x,self.gt,True);b=score(x,x,np.empty((0,2)),np.empty((0,2)),self.gt,False)
        r=aggregate([a,b]);self.assertEqual(r['pairs'],2);self.assertEqual(r['released_SR3_percent'],50)
        self.assertEqual(r['released_RMSE_mean_px'],2.5);self.assertEqual(r['paper_NCM'],1.5)

    def test_recall_initial_correct_denominator_vs_all_initial(self):
        x=np.array([[0.,0],[10,0],[20,0],[30,0]])
        y=x.copy();y[3]+=[0,9]
        r=aggregate([score(x,y,x[:3],y[:3],self.gt,True)])
        self.assertEqual(r['paper_recall_percent'],75);self.assertEqual(r['released_recall_macro_percent'],100)

    def test_clipped_SR_is_not_registration_accuracy(self):
        x=np.array([[0.,0],[10,0],[20,0],[30,0]])
        y=x.copy();y[1:,1]+=100
        s=score(x,y,x,y,self.gt,True)
        self.assertTrue(s['paper_SR5_clipped_correspondence_assumption'])
        self.assertFalse(s['released_SR3']);self.assertFalse(s['SR5_untruncated_correspondence_supplement'])

    def test_homogeneous_division(self):
        gt=np.array([[2.,0,0],[0,2,0],[0,0,2.]])
        x=np.array([[.5,1.25]])
        np.testing.assert_allclose(errors(x,x,gt),0)

    def test_unmodified_official_FSC_repeat(self):
        from scripts.recompute_fhreg_branch_metrics import OFFICIAL
        spec=importlib.util.spec_from_file_location('official',OFFICIAL/'utils/fsc.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        x=np.array([[0.,0],[10,0],[0,10],[10,10],[20,10],[10,20]])
        y=x+[1.25,-.75]
        a=mod.FSC(x,y,'affine',3,'Point');b=mod.FSC(x,y,'affine',3,'Point')
        for first,second in zip(a,b):np.testing.assert_array_equal(first,second)
        np.testing.assert_allclose(a[0],[[1,0,1.25],[0,1,-.75],[0,0,1]],atol=1e-10)


if __name__=='__main__':unittest.main()
