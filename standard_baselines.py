"""Standard numerical fixed-boundary baselines (not stock VC3D binaries).
Compare accepted ARAP chart with cotangent harmonic or symmetric-Dirichlet
objective via scipy L-BFGS-B from the same original published chart.
"""
import numpy as np
from scipy.optimize import minimize
from metric_flatten import *
from pathlib import Path
import json,time

def setup(P,mask,pitch):
    P=P.reshape(-1,3).astype(float);U=positions(mask,pitch)
    F=faces(mask);grad,area=intrinsic(P,F);J0=jacobian(U,F,grad)
    deg=np.bincount(F.ravel(),minlength=len(P));extreme=np.max(np.abs(np.log(singular_values(J0))),axis=1)>np.log(1.5)
    locked=np.zeros(len(P),dtype=bool);locked[F[extreme].ravel()]=1
    free=np.flatnonzero((deg==6)&~locked);fixed=np.flatnonzero((deg!=6)|locked)
    G=grad_matrix(F,grad,area,len(P));Gi=G[:,free]; Gb=G[:,fixed]
    return P,U,F,grad,area,free,fixed,G,Gi,Gb
def assess(P,F,U,mask,pitch):
    grad,area=intrinsic(P,F);det=np.linalg.det(jacobian(U,F,grad))
    result={'inverted_or_degenerate_triangles':int(np.sum(det<=1e-8))}
    if result['inverted_or_degenerate_triangles']:return result
    result.update(summarize(P,F,U))
    try:
        Q,r=rasterize(P,U,F,mask,pitch)
        result['raster_ok']=True
        result['result_metrics']=summarize(Q,F,positions(mask,pitch))
    except ValueError as e:
        result['raster_ok']=False;result['raster_error']=str(e)
    return result
def baselines(P,mask,pitch):
    t0=time.monotonic()
    P,U,F,g,ar,free,fixed,G,Gi,Gb=setup(P,mask,pitch)
    S=factorized((Gi.T@Gi).tocsc())
    V=U.copy();V[free]=S(-Gi.T@(Gb@U[fixed]))
    harmonic=assess(P,F,V,mask,pitch);harmonic['seconds']=time.monotonic()-t0
    t0=time.monotonic()
    # Restrict all optimization evaluation to same initial extreme anchors.
    # Use standard symmetric Dirichlet objective. The L-BFGS method is NOT
    # the official SLIM local/global code; compare objective, not claim stock timing.
    area=ar/ar.sum();sqrtar=np.repeat(np.sqrt(ar),2)
    d0=np.linalg.det(jacobian(U,F,g))
    s0=singular_values(jacobian(U,F,g))
    maxcond=np.maximum(s0[:,0]/s0[:,1],10.)
    svmin=np.minimum(s0[:,1],.2);svmax=np.maximum(s0[:,0],5.)
    rhsfixed=Gb@U[fixed]
    def obj(x):
        W=x.reshape(-1,2)*pitch
        J=((Gi@W+rhsfixed)/sqrtar[:,None]).reshape(-1,2,2)
        d=J[:,0,0]*J[:,1,1]-J[:,1,0]*J[:,0,1]
        if np.any(d<=0):return np.inf,np.zeros_like(x)
        ss=singular_values(J)
        if np.any(d<.25*d0) or np.any(d>4*d0) or np.any(ss[:,1]<svmin-1e-9) or np.any(ss[:,0]>svmax+1e-9) or np.any(ss[:,0]/ss[:,1]>maxcond+1e-9):
            return np.inf,np.zeros_like(x)
        T=np.sum(J**2,axis=(1,2));E=T*(1+1/d**2)-4
        cof=np.empty_like(J);cof[:,0,0]=J[:,1,1];cof[:,1,1]=J[:,0,0];cof[:,0,1]=-J[:,1,0];cof[:,1,0]=-J[:,0,1]
        deriv=(2*(1+1/d**2)[:,None,None]*J-2*(T/d**3)[:,None,None]*cof)*area[:,None,None]
        grad=(Gi.T@(deriv.reshape(-1,2)/sqrtar[:,None]))*pitch
        return float(np.sum(area*E)),grad.ravel()
    x=U[free].ravel()/pitch
    D=minimize(obj,x,method='L-BFGS-B',jac=True,options={'maxiter':48,'maxls':32,'ftol':1e-12,'gtol':1e-10,'maxcor':6})
    V=U.copy();V[free]=D.x.reshape(-1,2)*pitch
    sd=assess(P,F,V,mask,pitch)
    sd.update(seconds=time.monotonic()-t0,optimizer_iterations=int(D.nit),optimizer_status=str(D.message),initial_energy=obj(x)[0],final_energy=float(D.fun))
    return {'harmonic':harmonic,'symmetric_dirichlet_lbfgs':sd}
