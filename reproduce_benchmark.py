"""Reproduce the geometry comparisons on individually checked local inputs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
from metric_flatten import *
from standard_baselines import baselines
from dense_check import check
from fine_regrid import fine_regrid,fine_check
import argparse,hashlib,json,numpy as np
from scipy.ndimage import label,binary_fill_holes

def run_benchmark(data_dir,manifest,selected,out):
    d=Path(data_dir);results={}
    for n in selected:
        c=manifest['cases'][n];p=d/c['relative_input']
        if c['kind']=='tifxyz':P,m=load_tifxyz(p)
        else:P=np.load(p);m=np.isfinite(P).all(2)&(P>=0).all(2)
        if hashlib.sha256(np.ascontiguousarray(P).tobytes()).hexdigest()!=c['decoded_coordinate_sha256']:raise ValueError(f'input changed {n}')
        pitch=c['pitch'];Q,U,r=run(P,m,pitch,16)
        rc=check(P,U,Q,m,pitch,ss=4) if Q is not None else {'accepted':False,'reason':r['coarse_preview_error']}
        b=baselines(P,m,pitch)
        quad=m[:-1,:-1]&m[:-1,1:]&m[1:,:-1]&m[1:,1:]
        holes=binary_fill_holes(quad)&~quad
        r.update(valid_candidate=valid_candidate(r),coarse_raster_accepted=rc.get('max_vox',float('inf'))<=1.,quad_components=int(label(quad)[1]),enclosed_holes=int(label(holes)[1]))
        results[n]={'metric':r,'baselines':b,'raster':rc}
        print(n, json.dumps({'rms_original':r['original']['rms_log_stretch'],'rms_metric':r['continuous_uv']['rms_log_stretch'],'accept':valid_candidate(r),'max_raster_error':rc.get('max_vox')}),flush=True)
    Path(out).write_text(json.dumps(results,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data_dir');p.add_argument('out');p.add_argument('--manifest',default=str(Path(__file__).with_name('source_manifest.json')));p.add_argument('cases',nargs='*');a=p.parse_args();m=json.loads(Path(a.manifest).read_text());run_benchmark(a.data_dir,m,a.cases or list(m['cases']),a.out)
if __name__=='__main__':main()
