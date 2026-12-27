"""Reproject original triangulated mesh and resampled triangulation on the same
subpixel chart. This measures actual regrid deviation (not nearest-vertex
distance, which is not an error under reparameterization)."""
import numpy as np
from pathlib import Path
import json
from metric_flatten import *
def sample(P,U,F,shape,pitch,ss=4):
    # All source triangle vertices are bounded by unchanged domain boundary.
    uv=U/pitch*ss
    h,w=(np.asarray(shape)-1)*ss+1
    V=uv[F]
    lo=np.ceil(V.min(axis=1)-1e-8).astype(int);hi=np.floor(V.max(axis=1)+1e-8).astype(int)
    spans=hi-lo
    E=(V[:,1:]-V[:,0:1]).transpose(0,2,1);inv=np.linalg.inv(E)
    Q=np.full((h*w,3),np.nan,dtype=float);count=np.zeros(h*w,dtype=np.uint8)
    maxerr=0.
    for j in range(max(0,int(spans[:,1].max()))+1):
      for i in range(max(0,int(spans[:,0].max()))+1):
        cand=np.flatnonzero((spans[:,0]>=i)&(spans[:,1]>=j))
        if not len(cand):continue
        pos=lo[cand]+[i,j]
        w12=np.einsum('tij,tj->ti',inv[cand],pos-V[cand,0])
        ww=np.column_stack((1-w12.sum(axis=1),w12));inside=(ww>=-1e-8).all(axis=1)
        cand=cand[inside];pos=pos[inside];ww=ww[inside]
        if not len(cand):continue
        if np.any(pos[:,0]<0)|np.any(pos[:,0]>=w)|np.any(pos[:,1]<0)|np.any(pos[:,1]>=h):raise ValueError('out of grid')
        ids=pos[:,1]*w+pos[:,0];val=np.einsum('ti,tij->tj',ww,P[F[cand]])
        order=np.argsort(ids,kind='stable');ids=ids[order];val=val[order]
        same=np.diff(ids)==0
        if same.any(): maxerr=max(maxerr,float(np.max(np.linalg.norm(np.diff(val,axis=0)[same],axis=1))))
        u=np.r_[True,~same];ids=ids[u];val=val[u]
        exists=count[ids]>0
        if exists.any(): maxerr=max(maxerr,float(np.max(np.linalg.norm(Q[ids[exists]]-val[exists],axis=1))))
        Q[ids]=val;count[ids]+=1
    return Q,count>0,maxerr
def check(P,U,Q,mask,pitch,ss=4):
    F=faces(mask);p=P.reshape(-1,3)
    q=Q.reshape(-1,3).astype(np.float32).astype(float)
    native,ma,e0=sample(p,U.reshape(-1,2),F,mask.shape,pitch,ss)
    approx,mb,e1=sample(q,positions(mask,pitch),F,mask.shape,pitch,ss)
    if not np.array_equal(ma,mb):raise ValueError(f'dense UV domain changed: {ma.sum()} vs {mb.sum()}')
    err=np.linalg.norm(native[ma]-approx[ma],axis=1)
    return {'oversample':ss,'matched_sites':len(err),'source_overlap_max_vox':e0,'out_overlap_max_vox':e1,
      'mean_vox':float(err.mean()),'rms_vox':float(np.sqrt(np.mean(err**2))),
      'p95_vox':float(np.quantile(err,.95)),'p99_vox':float(np.quantile(err,.99)),'max_vox':float(err.max()),
      'fraction_le_1voxel':float(np.mean(err<=1)),'fraction_le_2voxel':float(np.mean(err<=2))}
