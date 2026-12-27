"""Reproduce center-plane CT preservation on public local arrays from manifest.
No detector, label, training, or reserved discovery is used.
"""
from pathlib import Path
import numpy as np,json,argparse,hashlib
from scipy.ndimage import map_coordinates
from metric_flatten import *
from dense_check import sample
from fine_regrid import fine_regrid

def sampled_gray(volume,points,origin_zyx=None):
    points=np.array(points,copy=True,dtype=np.float64)
    if origin_zyx is not None:points-=np.array(origin_zyx)
    ok=np.isfinite(points).all(-1)&(points>=0).all(-1)&(points<(np.array(volume.shape)-1)).all(-1)
    out=np.full(ok.shape,np.nan,dtype=np.float64)
    out[ok]=map_coordinates(volume,points[ok].T,order=1,mode='constant',cval=0,prefilter=False,output=np.float64)
    return out,ok
def stats(a,b):
    m=np.isfinite(a)&np.isfinite(b);e=np.abs(a[m]-b[m])
    return {'matched_sites':int(m.sum()),'mean_abs_gray':float(e.mean()),'rms_gray':float(np.sqrt(np.mean(e**2))),'p95_abs_gray':float(np.quantile(e,.95)),'max_abs_gray':float(e.max()),'corr':float(np.corrcoef(a[m],b[m])[0,1])}
def verified_input(path,rec):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=rec['decoded_npy_sha256']:raise ValueError('CT input checksum mismatch')
    return np.load(path,mmap_mode='r')
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('geometry_dir');parser.add_argument('out');parser.add_argument('--frag4-ct');parser.add_argument('--ph1447-ct');a=parser.parse_args()
    d=Path(a.geometry_dir);manifest=json.loads(Path(__file__).with_name('source_manifest.json').read_text());result={}
    if a.frag4_ct:
        P=np.load(d/'Frag4_optical.npy')
        m=np.isfinite(P).all(2)&(P>=0).all(2);Q,U,_=run(P,m,1,16);F=faces(m)
        V=verified_input(a.frag4_ct,manifest['ct_render_inputs']['Frag4'])
        true,_,_=sample(P.reshape(-1,3),U.reshape(-1,2),F,m.shape,1,ss=2)
        approx,_,_=sample(Q.astype(np.float32).reshape(-1,3),positions(m,1),F,m.shape,1,ss=2)
        result['Frag4']=stats(sampled_gray(V,true)[0],sampled_gray(V,approx)[0])
    if a.ph1447_ct:
        ct=verified_input(a.ph1447_ct,manifest['ct_render_inputs']['PH1447'])
        origin=[12416,2944,4992]
        for n in ('PH1447_w058','PH1447_w060'):
            P,M=load_tifxyz(d/n);Q,U,_=run(P,M,20,16);xyz=P.reshape(-1,3);F=faces(M)
            # Original chart, metric chart exact, coarse raster candidate.
            grids=[sample(xyz,positions(M,20),F,M.shape,20,ss=4)[0],
                   sample(xyz,U.reshape(-1,2),F,M.shape,20,ss=4)[0],
                   sample(Q.astype(np.float32).reshape(-1,3),positions(M,20),F,M.shape,20,ss=4)[0]]
            vals=[sampled_gray(ct,g[...,::-1],origin)[0] for g in grids]
            common=np.logical_and.reduce([np.isfinite(y) for y in vals]);result[n]=stats(vals[1][common],vals[2][common])
            del grids,vals
            # 4x finer TIFXYZ preview; same actual physical CT region, no
            # selection from ink or any model score.
            Qf,Mf=fine_regrid(P,U,M,20,4)
            lo=np.array([4992,2944,12416])-128;hi=np.array([5440,3200,12672])+128
            inside=((xyz>=lo)&(xyz<hi)).all(-1);F=F[inside[F].any(-1)]
            ref,ok,_=sample(xyz,U.reshape(-1,2),F,M.shape,20,ss=8)
            shape=((np.asarray(M.shape)-1)*8+1).tolist();ids=np.flatnonzero(ok);pos=ref[ids]
            rows,cols=np.unravel_index(ids,shape);rr=rows/2.;cc=cols/2.
            iy=np.minimum(np.floor(rr).astype(int),Qf.shape[0]-2);ix=np.minimum(np.floor(cc).astype(int),Qf.shape[1]-2)
            u=cc-ix;v=rr-iy;q00=Qf[iy,ix];q01=Qf[iy,ix+1];q10=Qf[iy+1,ix];q11=Qf[iy+1,ix+1]
            pred=np.where((u+v<=1)[:,None],q00*(1-u-v)[:,None]+q01*u[:,None]+q10*v[:,None],q01*(1-v)[:,None]+q10*(1-u)[:,None]+q11*(u+v-1)[:,None])
            allvalid=Mf[iy,ix]&Mf[iy,ix+1]&Mf[iy+1,ix]&Mf[iy+1,ix+1]
            g0,m0=sampled_gray(ct,pos[...,::-1],origin);g1,m1=sampled_gray(ct,pred[...,::-1],origin);good=m0&m1&allvalid
            result[n+'_fine_preview']=stats(g0[good],g1[good])
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
