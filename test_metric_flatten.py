import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from metric_flatten import *
from dense_check import check
from fine_regrid import fine_regrid,fine_check

class TestMetricFlatten(unittest.TestCase):
    def make(self,distort=True,hole=True):
        y,x=np.indices((35,43),dtype=float)
        # Smooth coordinate distortion, zero at all outer boundaries.
        if distort:x=x+1.25*np.sin(np.pi*x/42)*np.sin(2*np.pi*y/34)
        z=.005*(x-20)**2
        P=np.stack((x+50,y+30,z+10),-1).astype(np.float32)
        m=np.ones(y.shape,bool)
        if hole:m[12:16,16:22]=False
        P[~m]=-1
        return P,m
    def test_complete_quads_only(self):
        m=np.ones((2,2),bool);m[0,0]=False
        self.assertEqual(len(faces(m)),0)
        m[0,0]=True;self.assertEqual(len(faces(m)),2)
    def test_hole_and_metric(self):
        P,m=self.make();Q,U,r=run(P,m,1.,16)
        self.assertTrue(valid_candidate(r))
        self.assertLess(r['continuous_uv']['rms_log_stretch'],r['original']['rms_log_stretch'])
        self.assertTrue(np.array_equal((Q>=0).all(-1),m))
        F=faces(m);degree=np.bincount(F.ravel(),minlength=m.size).reshape(m.shape)
        fixed=m&(degree!=6);np.testing.assert_array_equal(Q[fixed],P[fixed])
        self.assertTrue(check(P,U,Q,m,1.,ss=4)['max_vox']<1)
    def test_determinism(self):
        P,m=self.make();A,Au,_=run(P,m,1.,8);B,Bu,_=run(P,m,1.,8)
        np.testing.assert_array_equal(A,B);np.testing.assert_array_equal(Au,Bu)
    def test_raster_finer(self):
        P,m=self.make();Q,U,_=run(P,m,1.,16)
        Qf,M=fine_regrid(P,U,m,1.,2)
        np.testing.assert_array_equal(M[::2,::2],m)
        self.assertLess(fine_check(P,U,m,1.,Qf,M,2)['max_vox'],1)
    def test_exact_mesh_obj(self):
        P,m=self.make();_,U,_=run(P,m,1.,4)
        with TemporaryDirectory() as td:
            p=Path(td)/'metric.obj';write_obj(p,P,U,m)
            lines=p.read_text().splitlines();v=np.array([list(map(float,x.split()[1:])) for x in lines if x.startswith('v ')],np.float32)
            self.assertTrue(np.array_equal(v,P[m]))
            self.assertEqual(sum(x.startswith('f ') for x in lines),len(faces(m)))
    def test_tifxyz_roundtrip(self):
        P,m=self.make();Q,U,_=run(P,m,1.,4)
        with TemporaryDirectory() as td:
            p=Path(td)/'a.tifxyz';write_tifxyz(p,Q,m,{'format':'tifxyz','scale':[1,1]});D,dm=load_tifxyz(p)
            np.testing.assert_array_equal(D,Q.astype(np.float32));np.testing.assert_array_equal(dm,m)
    def test_raster_failure_keeps_exact_chart(self):
        import metric_flatten as module
        P,m=self.make()
        with patch.object(module,'rasterize',side_effect=ValueError('forced coarse failure')):
            Q,U,r=module.run(P,m,1.,16)
            self.assertIsNone(Q);self.assertTrue(module.valid_candidate(r))
            self.assertIn('forced coarse failure',r['coarse_preview_error'])
            with TemporaryDirectory() as td:
                src=Path(td)/'source.tifxyz';out=Path(td)/'review'
                module.write_tifxyz(src,P,m,{'scale':[1,1]})
                with patch('sys.argv',['metric_flatten',str(src),str(out),'--raster-factor','1']):
                    module.main()
                r=json.loads((out/'report.json').read_text())
                self.assertTrue(r['accepted_chart'])
                self.assertTrue((out/'metric.obj').is_file())
                self.assertFalse((out/'metric.tifxyz').exists())
                self.assertFalse(r['raster_fidelity']['accepted'])
    def test_tifxyz_metadata_fresh(self):
        P,m=self.make()
        with TemporaryDirectory() as td:
            out=Path(td)/'new.tifxyz'
            meta={'scale':[1,1],'uuid':'old','source':'stale','area_cm2':100.,'area_vx2':123.,'volume':['invalid'],'target_volume':False,'bbox':[[-2,-2,-2],[2,2,2]]}
            fresh=write_tifxyz(out,P,m,meta)
            self.assertEqual(set(fresh),{'format','type','scale','uuid','bbox'})
            self.assertNotEqual(fresh['uuid'],meta['uuid'])
            self.assertEqual(fresh['bbox'],[P[m].min(0).tolist(),P[m].max(0).tolist()])
            self.assertEqual(fresh,json.loads((out/'meta.json').read_text()))
    def test_source_volume_binding(self):
        P,m=self.make()
        with TemporaryDirectory() as td:
            a=Path(td)/'a.tifxyz';b=Path(td)/'b.tifxyz';c=Path(td)/'c.tifxyz'
            meta={'scale':[1,1],'volume':20250521151220,'target_volume':'public-volume.zarr#vc-base-scale=2','source':'stale','area_vx2':123.}
            xa=write_tifxyz(a,P,m,meta);xb=write_tifxyz(b,P,m,meta)
            self.assertEqual(xa,xb)
            self.assertEqual(xa['volume'],meta['volume'])
            self.assertEqual(xa['target_volume'],meta['target_volume'])
            self.assertNotIn('source',xa);self.assertNotIn('area_vx2',xa)
            xc=write_tifxyz(c,P,m,{**meta,'volume':20250821151825})
            self.assertNotEqual(xa['uuid'],xc['uuid'])
    def test_degenerate(self):
        P,m=self.make();P[1,2]=P[1,1]
        with self.assertRaises(ValueError):run(P,m,1.,4)
    def test_reject_worsening(self):
        self.assertFalse(valid_candidate({'original':{'rms_log_stretch':.4,'p95_log_stretch':.7},'continuous_uv':{'rms_log_stretch':.41,'p95_log_stretch':.6,'min_jdet':.1}}))
if __name__=='__main__':unittest.main()
