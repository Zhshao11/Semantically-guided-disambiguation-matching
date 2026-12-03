"""Offline diagnostics tests; no forward, fitting, optimizer or fusion."""
import json
from pathlib import Path
import unittest

import numpy as np

from sdgm.prefusion_diagnostics import (bootstrap_mean, canonicalize, correspondence_diagnostics,
    group_bootstrap_weights, project, sample_coordinates, transform_diagnostics)


class DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.xy=np.array([[3.5,3.5],[35.5,35.5],[67.5,67.5],[99.5,99.5]])
        self.gt=np.array([[1.,0,0],[0,1,0],[0,0,1]])
        self.y=np.tile(self.xy,(4,1,1));self.flags=np.ones((4,4),np.int8)

    def corr(self,**changes):
        values=dict(ids=np.arange(4),source_xy=self.xy,targets=self.y,localization_valid=self.flags,
                    fit_eligible=self.flags,backend_inlier=self.flags,q=np.ones(4,bool),gt=self.gt,
                    success=[True,False,False,False])
        values.update(changes)
        return correspondence_diagnostics(**values)

    def test_noninteger_coordinate_mapping(self):
        index, normalized=sample_coordinates([[7.25,9.75]],[4,4],[1.5,1.5],[64,64])
        np.testing.assert_allclose(index,[[1.4375,2.0625]])
        np.testing.assert_allclose((normalized+1)*64/2-.5,index)
        index2,_=sample_coordinates([[7.25,9.75]],[2,2],[.5,.5],[128,128])
        np.testing.assert_allclose(index2*2+.5,[[7.25,9.75]])

    def test_known_affine_distance_and_direction(self):
        a=np.tile(self.gt[:2],(4,1,1));a[0,0,2]=2;a[1,0,2]=-2;a[2,1,2]=2
        r=transform_diagnostics(a,[1]*4,self.xy,[1]*4,self.gt)
        np.testing.assert_allclose(r['rmse'],[2,2,2,0])
        self.assertEqual(r['projection_difference'][0],4)
        self.assertAlmostEqual(r['error_cosine'][0],-1)
        self.assertAlmostEqual(r['error_cosine'][1],0)
        self.assertTrue(r['success'][0])

    def test_nearzero_direction_not_applicable(self):
        r=transform_diagnostics(np.tile(self.gt[:2],(4,1,1)),[1]*4,self.xy,[1]*4,self.gt)
        self.assertEqual(r['error_cosine'],[None]*6)
        self.assertEqual(r['error_cosine_missing_reason'],['nearzero_GT_error']*6)

    def test_general_affine_and_exact_thresholds(self):
        gt=np.array([[1.1,.2,4.5],[-.1,.9,-2.25],[0,0,1.]])
        a=np.tile(gt[:2],(4,1,1));a[1,0,2]+=3
        np.testing.assert_allclose(project(gt,self.xy),self.xy@gt[:2,:2].T+gt[:2,2])
        r=transform_diagnostics(a,[1]*4,self.xy,[1]*4,gt)
        self.assertTrue(r['success'][1]);self.assertAlmostEqual(r['rmse'][1],3)
        y=np.tile(self.xy,(4,1,1));y[0,:,0]+=2
        c,_,_=self.corr(targets=y)
        self.assertEqual(c['supports']['union']['correct_count'][0],4)

    def test_invalid_transform_and_empty_controls(self):
        a=np.tile(self.gt[:2],(4,1,1));a[1]=np.nan
        r=transform_diagnostics(a,[0,1,1,1],self.xy,[1]*4,self.gt)
        self.assertEqual(r['rmse'][:2],[None,None]);self.assertFalse(r['success'][0])
        self.assertEqual(r['missing_reason'][:2],['invalid_transform','nonfinite_transform'])
        r=transform_diagnostics(a,[1]*4,self.xy,[0]*4,self.gt)
        self.assertEqual(r['rmse'],[None]*4)

    def test_missing_unknown_and_known_invalid_are_distinct(self):
        y=self.y.copy();y[0,0]=np.nan
        unknown=self.flags.copy();unknown[1,1]=-1
        r,point,_=self.corr(targets=y,fit_eligible=unknown,backend_inlier=np.full((4,4),-1))
        self.assertEqual(point['point_state'][0,0],5)
        self.assertFalse(r['secondary']['fit_eligible']['available'])
        self.assertFalse(r['secondary']['backend_inlier']['available'])
        self.assertTrue(r['supports']['union']['available'])
        r,_,_=self.corr(localization_valid=unknown)
        self.assertFalse(r['supports']['union']['available'])
        invalid=self.flags.copy();invalid[0,0]=0
        r,point,_=self.corr(localization_valid=invalid)
        self.assertEqual(point['point_state'][0,0],0)

    def test_source_permutation(self):
        order=[3,1,0,2]
        a,point,_=self.corr()
        b,other,_=self.corr(ids=np.arange(4)[order],source_xy=self.xy[order],targets=self.y[:,order],
                          localization_valid=self.flags[:,order],fit_eligible=self.flags[:,order],
                          backend_inlier=self.flags[:,order])
        self.assertEqual(a,b)
        for k in point:np.testing.assert_array_equal(point[k],other[k])

    def test_complement_and_branch_permutation(self):
        y=self.y.copy()+10
        for h in range(4):y[h,h]=self.xy[h]
        a,_,_=self.corr(targets=y)
        s=a['supports']['union'];self.assertEqual(s['gain'],3)
        self.assertEqual(s['leave_out_loss'],[1]*4);self.assertEqual(s['union_correct'],4)
        self.assertEqual(s['cell_gain'],3);self.assertEqual(s['leave_out_cell_loss'],[1]*4)
        order=[2,0,3,1]
        b,_,_=self.corr(targets=y[order],success=np.array([1,0,0,0])[order])
        self.assertEqual(b['supports']['union']['gain'],s['gain'])
        np.testing.assert_array_equal(b['supports']['union']['correct_count'],np.array(s['correct_count'])[order])
        # Unequal counts also prove branch fields follow branch identity.
        y[1,0]=self.xy[0];a,_,_=self.corr(targets=y)
        b,_,_=self.corr(targets=y[order],success=np.array([1,0,0,0])[order])
        np.testing.assert_array_equal(b['supports']['union']['correct_count'],np.array(a['supports']['union']['correct_count'])[order])

    def test_identical_duplicate_not_extra_vote(self):
        ids=[0,1,2,3,0];order=[0,1,2,3,0]
        a,_,_=self.corr()
        b,_,_=self.corr(ids=ids,source_xy=self.xy[order],targets=self.y[:,order],
            localization_valid=self.flags[:,order],fit_eligible=self.flags[:,order],
            backend_inlier=self.flags[:,order],q=np.ones(5,bool))
        self.assertEqual(a,b)
        y=self.y[:,order].copy();y[0,-1,0]+=1
        with self.assertRaises(ValueError):self.corr(ids=ids,source_xy=self.xy[order],targets=y,
            localization_valid=self.flags[:,order],fit_eligible=self.flags[:,order],
            backend_inlier=self.flags[:,order],q=np.ones(5,bool))

    def test_common_union_and_empty_denominators(self):
        f=np.eye(4,dtype=np.int8)
        r,_,_=self.corr(localization_valid=f)
        self.assertEqual(r['supports']['common']['support_size'],0)
        self.assertEqual(r['supports']['union']['support_size'],4)
        self.assertEqual(r['supports']['common']['correct_valid_precision'],[None]*4)
        self.assertEqual(r['supports']['union']['correct_valid_precision'],[1]*4)
        self.assertEqual(r['supports']['union']['correct_support_coverage'],[.25]*4)
        r,_,_=self.corr(q=np.zeros(4,bool))
        self.assertEqual(r['q_cells'],0);self.assertIsNone(r['supports']['union']['union_cell_coverage'])

    def test_no_success_is_separate_from_failed_addition(self):
        r,_,_=self.corr(success=[False]*4)
        s=r['supports']['union'];self.assertIsNone(s['failed_addition_to_success'])
        self.assertEqual(s['all_failed_union_correct'],4)
        r,_,_=self.corr();self.assertIsNone(r['supports']['union']['all_failed_union_correct'])

    def test_bootstrap_groups_and_determinism(self):
        groups=['A','A','B','B','B','C'];names,draws,w=group_bootstrap_weights(groups,50,12)
        np.testing.assert_array_equal(w[:,0],w[:,1])
        np.testing.assert_array_equal(w[:,2],w[:,3]);np.testing.assert_array_equal(w[:,3],w[:,4])
        for j,draw in enumerate(draws):
            for i,g in enumerate(groups):self.assertEqual(w[j,i],sum(names[x]==g for x in draw))
        _,d2,w2=group_bootstrap_weights(groups,50,12)
        np.testing.assert_array_equal(draws,d2);np.testing.assert_array_equal(w,w2)
        self.assertEqual(bootstrap_mean([1,2,3,4,None,6],w),bootstrap_mean([1,2,3,4,None,6],w2))

    def test_real_952_pair_regression(self):
        root=Path('artifacts/four_branch_localization_20261203/run/evaluation')
        rows=[json.loads(s) for s in (root/'pairs.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows),952);self.assertEqual(len({r['source_group_id'] for r in rows}),238)
        old=np.array([r['coarse_success'] for r in rows]);new=np.array([r['final_success'] for r in rows])
        np.testing.assert_array_equal(old.sum(0),[337,536,500,445])
        np.testing.assert_array_equal(new.sum(0),[407,572,542,496])
        np.testing.assert_array_equal((~old&new).sum(0),[90,74,85,92])
        np.testing.assert_array_equal((old&~new).sum(0),[20,38,43,41])
        self.assertEqual(old.any(1).sum(),601);self.assertEqual(new.any(1).sum(),657)
        self.assertEqual((~old.any(1)&new.any(1)).sum(),85);self.assertEqual((old.any(1)&~new.any(1)).sum(),29)


if __name__=='__main__':unittest.main()
