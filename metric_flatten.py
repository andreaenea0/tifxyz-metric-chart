"""Fixed-boundary metric regrid of a native TIFXYZ. No CT or ink fitting.

A conservative optional reparameterization: no vertex is moved in 3D until
the accepted 2D chart is sampled on the original lattice. Only complete
quads are triangulated (the same diagonal as VC3D meshGrid). Free interior UV vertices follow local/global ARAP.
Boundary/hole vertices are fixed. Every accepted UV triangle is orientation
preserving; inverse rasterization checks unique 3D value wherever triangles
meet. Outgoing TIFXYZ is a piecewise-linear resampling, not a CT refit.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from PIL import Image
from pathlib import Path
import json, argparse, time, hashlib, uuid

def faces(mask):
    h,w=mask.shape
    ids=np.arange(h*w,dtype=np.int32).reshape(h,w)
    a,b,c,d=ids[:-1,:-1],ids[:-1,1:],ids[1:,:-1],ids[1:,1:]
    # Match VC3D SurfaceMeshing::meshGrid: full valid quads only, same
    # diagonal (r+1,c)-(r,c+1); cyclic orientation preserved.
    good=mask[:-1,:-1]&mask[:-1,1:]&mask[1:,:-1]&mask[1:,1:]
    return np.concatenate((np.stack((a,b,c),-1)[good],np.stack((b,d,c),-1)[good]))

def positions(mask,pitch):
    r,c=np.indices(mask.shape,dtype=np.float64)
    return np.stack((c,r),-1).reshape(-1,2)*pitch

def intrinsic(P,F):
    e=P[F[:,1]]-P[F[:,0]]
    f=P[F[:,2]]-P[F[:,0]]
    l=np.linalg.norm(e,axis=1)
    if np.any(l<1e-10): raise ValueError('zero length edge')
    x=np.sum(e*f,axis=1)/l
    y=np.linalg.norm(np.cross(e,f),axis=1)/l
    if np.any(y<1e-8): raise ValueError('degenerate triangle')
    # Gradient operator of the 2D intrinsic reference.
    IQ=np.zeros((len(F),2,2))
    IQ[:,0,0]=1/l; IQ[:,0,1]=-x/(l*y); IQ[:,1,1]=1/y
    area=.5*l*y
    grad=np.concatenate((-IQ.sum(axis=1,keepdims=True),IQ),axis=1)
    return grad,area

def grad_matrix(F,grad,area,n):
    cols=np.broadcast_to(F[:,None,:],(len(F),2,3))
    rows=np.broadcast_to(np.arange(2*len(F)).reshape(-1,2,1),cols.shape)
    vals=grad.transpose(0,2,1)*np.sqrt(area)[:,None,None]
    return sparse.coo_matrix((vals.ravel(),(rows.ravel(),cols.ravel())),shape=(2*len(F),n)).tocsr()

def jacobian(U,F,grad):
    return np.einsum('tij,tik->tjk',grad,U[F])
def polar(J):
    # Closed-form nearest rotation to 2x2 J^T. No SVD in the inner loop.
    a=J[:,0,0]+J[:,1,1]; b=J[:,1,0]-J[:,0,1]
    d=np.hypot(a,b)
    if np.any(d<1e-10): raise ValueError('undefined polar')
    R=np.empty_like(J);R[:,0,0]=R[:,1,1]=a/d;R[:,1,0]=b/d;R[:,0,1]=-b/d
    return R
def singular_values(J):
    # Stable singular values, require positive determinant separately.
    tr=np.sum(J**2,axis=(1,2))
    det=np.abs(np.linalg.det(J))
    high=np.sqrt(.5*(tr+np.sqrt(np.maximum(0,tr**2-4*det**2))))
    low=det/high
    return np.column_stack((high,low))

def objective(U,F,grad,area):
    J=jacobian(U,F,grad)
    r=polar(J)
    return float(np.sum(area*np.sum((J-r)**2,axis=(1,2)))/area.sum())
def solve(P,mask,pitch,iterations=20):
    F=faces(mask);U=positions(mask,pitch);base=U.copy()
    if len(F)==0: raise ValueError('no valid triangles')
    grad,area=intrinsic(P,F)
    # Interior vertices of this diagonalized rectilinear domain have six
    # incident triangles. Everything on outer edges, holes and tears fixed.
    degree=np.bincount(F.ravel(),minlength=len(P))
    initial=jacobian(U,F,grad)
    extreme=np.max(np.abs(np.log(singular_values(initial))),axis=1)>np.log(1.5)
    locked=np.zeros(len(P),dtype=bool)
    # Severe geometry faults need actual tracing correction, not resampling.
    # Preserve the three vertices of every initially extreme triangle.
    locked[F[extreme].ravel()]=True
    free=np.flatnonzero((degree==6)&~locked)
    if not len(free): return U,F,{'free':0,'iter':0}
    fixed=np.flatnonzero((degree!=6)|locked)
    G=grad_matrix(F,grad,area,len(P));Gi=G[:,free]; Gb=G[:,fixed]
    rhsfixed=Gb@U[fixed]
    solver=factorized((Gi.T@Gi).tocsc())
    J0=jacobian(U,F,grad); d0=np.linalg.det(J0)
    # No new extreme local stretch, independent of global average. On a
    # initially extreme triangle allow its pre-existing extreme but not worse.
    s0=singular_values(J0)
    min_sv=np.minimum(s0[:,1],.2)
    max_sv=np.maximum(s0[:,0],5.)
    max_cond=np.maximum(s0[:,0]/s0[:,1],10.)
    hist=[objective(U,F,grad,area)]
    for k in range(iterations):
        J=jacobian(U,F,grad)
        R=polar(J);rhs=Gi.T@(R.reshape(-1,2)*np.repeat(np.sqrt(area),2)[:,None]-rhsfixed)
        target=solver(rhs)
        delta=target-U[free]
        if np.max(np.abs(delta))<1e-5*pitch: break
        accepted=False
        for line in range(18):
            V=U.copy();V[free]+=2.**(-line)*delta
            JJ=jacobian(V,F,grad)
            d=np.linalg.det(JJ)
            if np.any(d<=0) or np.any(d<.25*d0) or np.any(d>4*d0):continue
            ss=singular_values(JJ)
            if np.any(ss[:,1]<min_sv-1e-10) or np.any(ss[:,0]>max_sv+1e-10) or np.any(ss[:,0]/ss[:,1]>max_cond+1e-10):continue
            obj=objective(V,F,grad,area)
            if obj <= hist[-1]+1e-12:
                U=V;hist.append(obj);accepted=True;break
        if not accepted: break
    assert np.array_equal(U[fixed],base[fixed])
    assert np.all(np.linalg.det(jacobian(U,F,grad))>0)
    return U,F,{'free':int(len(free)),'locked_extreme':int(locked.sum()),'extreme_input_triangles':int(extreme.sum()),'iter':len(hist)-1,'energy':hist,'max_uv_shift':float(np.max(np.linalg.norm(U-base,axis=1)))}
def rasterize(P,U,F,mask,pitch):
    uv=U/pitch
    h,w=mask.shape; Q=np.full_like(P,-1.)
    # Isolated grid vertices (no complete triangles) remain exact.
    degree=np.bincount(F.ravel(),minlength=len(P))
    iso=mask.ravel()&(degree==0)
    Q[iso]=P[iso]
    cnt=np.zeros(len(P),dtype=np.int16);cnt[iso]=1
    V=uv[F]
    lo=np.ceil(V.min(axis=1)-1e-8).astype(int);hi=np.floor(V.max(axis=1)+1e-8).astype(int)
    # Rectangle candidate vectorization; cap catches unexpected distortions.
    spans=hi-lo
    if np.max(spans)>8: raise ValueError('UV bbox too large')
    E=(V[:,1:]-V[:,0:1]).transpose(0,2,1)
    inv=np.linalg.inv(E)
    maxerr=0.
    for j in range(max(0,int(spans[:,1].max()))+1):
      for i in range(max(0,int(spans[:,0].max()))+1):
        cand=np.flatnonzero((spans[:,0]>=i)&(spans[:,1]>=j))
        if not len(cand):continue
        pos=lo[cand]+[i,j]
        w12=np.einsum('tij,tj->ti',inv[cand],pos-V[cand,0])
        ww=np.column_stack((1-w12.sum(axis=1),w12))
        inside=(ww>=-1e-8).all(axis=1)
        cand=cand[inside];pos=pos[inside];ww=ww[inside]
        if not len(cand):continue
        if np.any(pos[:,0]<0)|np.any(pos[:,0]>=w)|np.any(pos[:,1]<0)|np.any(pos[:,1]>=h):raise ValueError('out of grid')
        ids=pos[:,1]*w+pos[:,0]
        val=np.einsum('ti,tij->tj',ww,P[F[cand]])
        # Sort to resolve multiple triangles with the same pixel in this batch.
        order=np.argsort(ids,kind='stable');ids=ids[order];val=val[order]
        same=np.diff(ids)==0
        if same.any(): maxerr=max(maxerr,float(np.max(np.linalg.norm(np.diff(val,axis=0)[same],axis=1))))
        unique=np.r_[True,~same]
        ids=ids[unique];val=val[unique]
        exists=cnt[ids]>0
        if exists.any(): maxerr=max(maxerr,float(np.max(np.linalg.norm(Q[ids[exists]]-val[exists],axis=1))))
        Q[ids]=val;cnt[ids]+=1
    if maxerr>1e-4*pitch: raise ValueError(f'overlapping inverse raster: {maxerr}')
    if not np.array_equal(cnt>0,mask.ravel()): raise ValueError('mask changed in regrid')
    boundary=(degree!=6)&mask.ravel()
    if not np.allclose(Q[boundary],P[boundary],rtol=0,atol=1e-7*pitch):raise ValueError('boundary changed')
    Q[boundary]=P[boundary] # preserve exact bytes at anchor coordinates
    return Q,{'raster_overlap_max_vox':maxerr,'fixed_vertices':int(boundary.sum()),'mask_equal':True}
def summarize(P,F,U):
    grad,ar=intrinsic(P,F)
    J=jacobian(U,F,grad)
    s=np.linalg.svd(J,compute_uv=False)
    area=ar/ar.sum()
    # Symmetric metric distortion: log singular values and ratios from
    # flat-to-3D and 3D-to-flat. Zero is ideal. Equal to inverse singular
    # values in log abs. Percentile weights are by intrinsic triangle area.
    e=np.sqrt(np.mean(np.log(s)**2,axis=1));aniso=np.log(s[:,0]/s[:,1])
    q=lambda x,p:float(x[np.argsort(x)[np.minimum(len(x)-1,np.searchsorted(np.cumsum(area[np.argsort(x)]),p))]])
    return {'triangles':len(F),'area':float(ar.sum()),'rms_log_stretch':float(np.sqrt(np.sum(area*e**2))), 'p95_log_stretch':q(e,.95),'p95_abs_log_area':q(np.abs(np.log(np.prod(s,axis=1))),.95),'p95_log_anisotropy':q(aniso,.95),'area_frac_both_within_10pct':float(area[((s>.9)&(s<1.1)).all(1)].sum()),'min_jdet':float(np.linalg.det(J).min()),'max_condition':float((s[:,0]/s[:,1]).max()),'min_sv':float(s.min()),'max_sv':float(s.max())}
def iterations_invalid(iters):
    return not isinstance(iters,(int,np.integer)) or iters<1
def solve_chart(P,mask,pitch,iters):
    """Solve exact chart only. Optional raster cannot affect chart acceptance."""
    P=np.asarray(P,dtype=float);mask=np.asarray(mask,dtype=bool)
    if P.ndim!=3 or P.shape[:2]!=mask.shape or P.shape[2]!=3:
        raise ValueError('expected (height,width,3) and matching mask')
    if not np.isfinite(pitch) or pitch<=0 or not np.isfinite(P[mask]).all():
        raise ValueError('invalid pitch or valid coordinate')
    if iterations_invalid(iters): raise ValueError('iterations must be positive')
    P=P.reshape(-1,3);t=time.monotonic()
    U,F,rec=solve(P,mask,pitch,iters)
    old=summarize(P,F,positions(mask,pitch));solved=summarize(P,F,U)
    rec['seconds']=time.monotonic()-t
    return U.reshape(mask.shape+(2,)),dict(original=old,continuous_uv=solved,solver=rec)

def coarse_preview(P,mask,pitch,U):
    """Compute a sampled preview, independently rejectable from the UV chart."""
    P=np.asarray(P,dtype=float).reshape(-1,3);mask=np.asarray(mask,dtype=bool)
    U=np.asarray(U,dtype=float).reshape(-1,2);F=faces(mask)
    Q,rc=rasterize(P,U,F,mask,pitch)
    after=summarize(Q,F,positions(mask,pitch))
    fixed=(np.linalg.norm(U-positions(mask,pitch),axis=1)<1e-8*pitch)&mask.ravel()
    if not np.allclose(Q[fixed],P[fixed],rtol=0,atol=1e-7*pitch):
        raise ValueError('unchanged UV vertex moved in resample')
    Q[fixed]=P[fixed]
    delta=np.linalg.norm(Q-P,axis=1)[mask.ravel()]
    rc['mean_lattice_remap_vox']=float(delta.mean())
    rc['p95_lattice_remap_vox']=float(np.quantile(delta,.95))
    rc['max_lattice_remap_vox']=float(delta.max())
    return Q.reshape(mask.shape+(3,)),after,rc

def run(P,mask,pitch,iters):
    """Benchmark convenience API: chart plus optional coarse preview.
    Returns Q=None and an explicit refusal if coarse raster fails.
    """
    t=time.monotonic()
    U,rec=solve_chart(P,mask,pitch,iters)
    try:
        Q,after,rc=coarse_preview(P,mask,pitch,U)
        rec['resampled_tifxyz']=after
        rec['solver'].update(rc)
    except (ValueError,FloatingPointError,np.linalg.LinAlgError) as e:
        Q=None;rec['coarse_preview_error']=str(e)
    rec['solver']['seconds']=time.monotonic()-t
    return Q,U,rec

def load_tifxyz(src):
    src=Path(src)
    P=np.stack([np.asarray(Image.open(src/f'{k}.tif')) for k in 'xyz'],-1)
    mask=np.isfinite(P).all(2)&(P>=0).all(2)
    if (src/'mask.tif').exists(): mask &= np.asarray(Image.open(src/'mask.tif'))>0
    return P,mask
def source_declared_volume_binding(meta):
    """Preserve scalar acquisition binding as data, never infer or verify it.
    target_volume may include the source base-scale selector.
    """
    binding={}
    for key in ('volume','target_volume'):
        v=meta.get(key)
        if (type(v) is str and v.strip()) or (type(v) is int and v>0):
            binding[key]=v
    return binding

def write_tifxyz(out,Q,mask,meta):
    """Write a new TIFXYZ, never copy stale measurements or source identity.
    Acquisition binding is documented separately in the CLI source report;
    the review output must be opened in the original acquisition.
    """
    Q=np.asarray(Q,dtype=np.float32).copy();mask=np.asarray(mask,dtype=bool)
    if Q.shape!=mask.shape+(3,) or not mask.any() or not np.isfinite(Q[mask]).all():
        raise ValueError('invalid sampled geometry')
    scale=np.array(meta['scale'],dtype=float)
    if scale.shape!=(2,) or not np.isfinite(scale).all() or np.any(scale<=0):
        raise ValueError('invalid output scale')
    Q[~mask]=-1
    binding=source_declared_volume_binding(meta)
    digest=hashlib.sha256(Q.tobytes()+mask.tobytes()+np.asarray(scale,dtype='<f8').tobytes())
    if binding:
        digest.update(json.dumps(binding,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())
    h=digest.hexdigest()
    fresh={'type':'seg','format':'tifxyz','scale':scale.tolist(),
           'bbox':[Q[mask].min(axis=0).tolist(),Q[mask].max(axis=0).tolist()],
           'uuid':str(uuid.uuid5(uuid.NAMESPACE_URL,'metric-regrid:'+h))}
    fresh.update(binding)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    for i,k in enumerate('xyz'): Image.fromarray(Q[...,i]).save(out/f'{k}.tif',compression='tiff_adobe_deflate')
    (out/'meta.json').write_text(json.dumps(fresh,indent=2)+'\n')
    return fresh

def write_obj(path,P,U,mask):
    """Metric UVs (voxel units); same vertices/faces as the valid-quad mesh.
    All source TIFXYZ float32 vertices roundtrip with %.9g.
    """
    P=np.asarray(P,dtype=np.float32).reshape(-1,3);uv=np.asarray(U,dtype=float).reshape(-1,2)
    F=faces(mask);valid=np.flatnonzero(mask.ravel())
    remap=np.zeros(len(P),dtype=np.int64);remap[valid]=np.arange(1,len(valid)+1)
    with Path(path).open('x') as out:
        out.write('# XYZ source geometry, metric UVs in native voxel units, y increases down\n')
        for p in P[valid]: out.write('v %.9g %.9g %.9g\n'%tuple(p))
        for t in uv[valid]: out.write('vt %.17g %.17g\n'%tuple(t))
        for i,j,k in remap[F]: out.write(f'f {i}/{i} {j}/{j} {k}/{k}\n')

def valid_candidate(rec):
    a=rec['original'];b=rec['continuous_uv']
    return b['rms_log_stretch']<a['rms_log_stretch'] and b['p95_log_stretch']<=a['p95_log_stretch'] and b['min_jdet']>0

def geometry_sha(P,mask):
    h=hashlib.sha256(P.astype(np.float32).tobytes()+mask.tobytes())
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',help='source TIFXYZ folder with meta.json')
    parser.add_argument('out',help='new output folder')
    parser.add_argument('--iterations',type=int,default=16)
    parser.add_argument('--raster-factor',type=int,choices=(0,1,2,4),default=0,
        help='optional TIFXYZ sampling (1 source pitch, 2/4 finer); default exact OBJ only')
    a=parser.parse_args()
    src=Path(a.source);out=Path(a.out)
    if out.exists(): raise ValueError('output already exists')
    P,mask=load_tifxyz(src);meta_bytes=(src/'meta.json').read_bytes();meta=json.loads(meta_bytes)
    scale=np.array(meta['scale'],dtype=float)
    if len(scale)!=2 or not np.isfinite(scale).all() or np.any(scale<=0) or not np.isclose(scale[0],scale[1],rtol=1e-6,atol=0):
        raise ValueError('positive isotropic source scale required')
    pitch=1./scale[0]
    uv,receipt=solve_chart(P,mask,pitch,a.iterations)
    receipt['source_geometry_sha256']=geometry_sha(P,mask)
    receipt['source_pitch_vox']=float(pitch)
    receipt['source_meta_sha256']=hashlib.sha256(meta_bytes).hexdigest()
    receipt['source_uuid']=meta.get('uuid')
    receipt['output_acquisition_note']='must use the same verified acquisition as source; no inferred registration'
    binding=source_declared_volume_binding(meta)
    receipt['source_declared_volume_binding']=binding
    receipt['source_binding_status']='source-declared only; acquisition/registration not independently verified'
    receipt['source_meta_fields_not_copied']=sorted(set(meta)-{'type','format','scale','bbox','uuid'}-set(binding))
    receipt['accepted_chart']=valid_candidate(receipt)
    out.mkdir(parents=True,exist_ok=False)
    if receipt['accepted_chart']:
        write_obj(out/'metric.obj',P,uv,mask)
        receipt['exact_mesh_obj']='metric.obj; metric UV units are native voxels'
        if a.raster_factor:
            try:
                if a.raster_factor==1:
                    from dense_check import check
                    Q,after,rc=coarse_preview(P,mask,pitch,uv)
                    receipt['resampled_tifxyz']=after
                    M=mask;report=check(P,uv,Q,mask,pitch,ss=4)
                else:
                    from fine_regrid import fine_regrid,fine_check
                    Q,M=fine_regrid(P,uv,mask,pitch,a.raster_factor)
                    report=fine_check(P,uv,mask,pitch,Q,M,a.raster_factor)
                receipt['raster_fidelity']=report
                # A sampled gate is not proof of continuous exactness. Default
                # refusal above one native voxel at any sampled point.
                report['accepted']=bool(report['max_vox']<=1.0 and report['source_overlap_max_vox']<=1e-5 and (report.get('out_overlap_max_vox',report.get('resampled_overlap_max_vox',np.inf))<=1e-5))
                if report['accepted']:
                    m=dict(meta);m['scale']=(scale*a.raster_factor).tolist()
                    receipt['output_tifxyz_meta']=write_tifxyz(out/'metric.tifxyz',Q,M,m)
                    receipt['output_geometry_sha256']=geometry_sha(Q,M)
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as e:
                receipt['raster_fidelity']={'accepted':False,'reason':str(e)}
    (out/'report.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'accepted_chart':receipt['accepted_chart'],'raster':receipt.get('raster_fidelity')},indent=2))

if __name__=='__main__': main()
