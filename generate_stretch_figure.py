"""Geometry-only paired heatmaps using verified public PHerc1447 input grids.
This is source code; the generated figure derives from CC BY-NC source
geometry and has separate data provenance. No raw CT or ink is read.
"""
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from pathlib import Path
import argparse,hashlib,json
from metric_flatten import load_tifxyz,faces,positions,intrinsic,jacobian,solve_chart

try:
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    heading=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',26)
    small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
except OSError:font=heading=small=ImageFont.load_default()
colors=np.array([[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],float)
scale=.35
def colour(z):
    q=np.clip(z/scale,0,1)*4;i=np.minimum(q.astype(int),3);f=q-i
    return np.rint(colors[i]*(1-f[:,None])+colors[i+1]*f[:,None]).astype(np.uint8)
def render(P,F,uv,mask,fac=2):
    grad,ar=intrinsic(P.reshape(-1,3),F)
    s=np.linalg.svd(jacobian(uv.reshape(-1,2),F,grad),compute_uv=False)
    z=np.sqrt(np.mean(np.log(s)**2,axis=1));c=colour(z)
    h,w=mask.shape;im=Image.new('RGB',(w*fac,h*fac),(210,210,210));d=ImageDraw.Draw(im)
    ij=np.stack(np.unravel_index(F.ravel(),mask.shape),-1).reshape(-1,3,2)
    for t,C in zip(ij,c):
        pts=[(int(x*fac),int(y*fac)) for y,x in t]
        d.polygon(pts,fill=tuple(int(x) for x in C))
    return im,float(np.sqrt(np.sum((ar/ar.sum())*z*z))),float(np.sum(ar[z>scale])/ar.sum())
def generate(data_dir,output,manifest):
    pan=[]
    for n in ('PH1447_w058','PH1447_w060'):
        c=manifest['cases'][n];P,M=load_tifxyz(Path(data_dir)/c['relative_input'])
        if hashlib.sha256(np.ascontiguousarray(P).tobytes()).hexdigest()!=c['decoded_coordinate_sha256']:
            raise ValueError(f'geometry differs from pinned public input: {n}')
        pitch=c['pitch'];F=faces(M);U,_=solve_chart(P,M,pitch,16)
        pan.append((n.replace('_',' '),render(P,F,positions(M,pitch),M),render(P,F,U,M)))
    w=max(a[0].width for _,a,b in pan);h=sum(a[0].height+52 for _,a,b in pan)+158
    im=Image.new('RGB',(w*2+72,h),(248,248,248));d=ImageDraw.Draw(im)
    d.text((20,12),'Metric chart refinement: fixed physical mesh, lower UV stretch',font=heading,fill=(20,20,20))
    d.text((20,46),'Same public source triangles shown at original grid indices; gray = no complete quad. Colors saturated at 0.35.',font=small,fill=(40,40,40))
    y=86
    for n,b,a in pan:
        d.text((20,y),f'{n} | published initial UV  RMS {b[1]:.5f}  (>{scale:g}: {100*b[2]:.1f}% area)',font=font,fill='black')
        d.text((w+42,y),f'{n} | refined exact UV  RMS {a[1]:.5f}  (>{scale:g}: {100*a[2]:.1f}% area)',font=font,fill='black')
        im.paste(b[0],(20,y+26));im.paste(a[0],(w+42,y+26));y+=b[0].height+52
    x=20;barw=440;grad=colour(np.linspace(0,scale,barw))
    for i,r in enumerate(grad):d.line((x+i,y,x+i,y+14),fill=tuple(int(v) for v in r))
    d.text((x,y+18),'0 (isometric)',font=small,fill='black')
    d.text((x+barw-32,y+18),'>0.35',font=small,fill='black')
    d.text((x+barw+25,y),'Per-triangle RMS of log(singular values); area-weighted global RMS above.',font=small,fill='black')
    d.text((20,h-35),'Source: Vesuvius Challenge public PHerc1447 meshes w058/w060, original acquisition 20250521151220, CC BY-NC data; geometry-only review.',font=small,fill='black')
    im.save(output)
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('data_dir');parser.add_argument('output');parser.add_argument('--manifest',default=str(Path(__file__).with_name('source_manifest.json')));a=parser.parse_args()
    generate(a.data_dir,a.output,json.loads(Path(a.manifest).read_text()))
if __name__=='__main__':main()
