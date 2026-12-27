"""Conservative finer resampling. Exact OBJ remains the source of truth."""
import numpy as np
from pathlib import Path
import json,time
from metric_flatten import *
from dense_check import sample

def fine_regrid(P,U,mask,pitch,factor=4):
    p=P.reshape(-1,3).astype(float);uv=U.reshape(-1,2);F=faces(mask)
    q,m,e=sample(p,uv,F,mask.shape,pitch,ss=factor)
    outshape=tuple((np.array(mask.shape)-1)*factor+1)
    Q=q.reshape(outshape+(3,));M=m.reshape(outshape)
    # Vertices with no supported quads are not geometry but may be valid
    # TIFXYZ positions; preserve them exactly at corresponding grid sites.
    deg=np.bincount(F.ravel(),minlength=len(p)).reshape(mask.shape)
    iso=mask&(deg==0); Q[::factor,::factor][iso]=P[iso];M[::factor,::factor][iso]=True
    if not np.array_equal(M[::factor,::factor],mask):raise ValueError('coarse validity changed')
    if e>1e-5:raise ValueError(f'overlap {e}')
    Q[~M]=-1.
    return Q.astype(np.float32),M
def fine_check(P,U,mask,pitch,Q,M,factor):
    p=P.reshape(-1,3);uv=U.reshape(-1,2);F=faces(mask)
    ref,ma,e0=sample(p,uv,F,mask.shape,pitch,ss=2*factor)
    q=Q.reshape(-1,3).astype(float);FF=faces(M)
    approx,mb,e1=sample(q,positions(M,pitch/factor),FF,M.shape,pitch/factor,ss=2)
    if not np.array_equal(ma,mb):raise ValueError('fine sampled support changed')
    err=np.linalg.norm(ref[ma]-approx[ma],axis=1)
    return dict(factor=factor,matched_sites=len(err),max_vox=float(err.max()),p95_vox=float(np.quantile(err,.95)),p99_vox=float(np.quantile(err,.99)),mean_vox=float(err.mean()),fraction_le_1voxel=float(np.mean(err<=1)),source_overlap_max_vox=e0,resampled_overlap_max_vox=e1)
