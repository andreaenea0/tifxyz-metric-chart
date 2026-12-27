"""Optional reproducibility helper. Fetch only identified public geometry objects
and small PPM byte ranges. Stops on access or checksum failure. No private data.
This was not run during the benchmark; earlier verified local copies were used.
"""
import argparse,json,hashlib,urllib.request,pathlib
import numpy as np
from PIL import Image
def sha(x):return hashlib.sha256(x).hexdigest()
def get(url,n,range_=None):
    hdr={'Accept-Encoding':'identity'}
    if range_:hdr['Range']=f'bytes={range_[0]}-{range_[1]}'
    req=urllib.request.Request(url,headers=hdr)
    with urllib.request.urlopen(req,timeout=30) as r:
        if range_:
            if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {range_[0]}-{range_[1]}/'):raise RuntimeError('range denied/mismatch')
        elif r.status!=200:raise RuntimeError('non-success')
        b=r.read(n+1)
    if len(b)>n:raise RuntimeError('bounded read exceeded')
    return b
def build(data_dir,manifest,cases):
    out=pathlib.Path(data_dir);out.mkdir(parents=True,exist_ok=True)
    for k in cases:
        c=manifest['cases'][k];p=out/c['relative_input']
        if p.exists(): raise ValueError(f'not overwriting {p}')
        if c['kind']=='tifxyz':
            p.mkdir()
            for item in c['coordinates']:
                b=get(item['url'],item['bytes'])
                if len(b)!=item['bytes'] or sha(b)!=item['sha256']:raise ValueError('coordinate checksum')
                (p/item['name']).write_bytes(b)
            b=get(c['public_object_prefix']+'meta.json',16384)
            if sha(b)!=c['meta_sha256']:raise ValueError('meta checksum')
            (p/'meta.json').write_bytes(b)
            a=np.stack([np.asarray(Image.open(p/f'{x}.tif')) for x in 'xyz'],-1)
        else:
            rows=[];raw=[];n=(c['col_last']-c['col_first']+1)*48
            for i,r in enumerate(c['rows']):
                begin=c['header_bytes']+(r*c['width']+c['col_first'])*48
                b=get(c['url'],n,(begin,begin+n-1))
                if len(b)!=n:raise ValueError('range length')
                if 'range_sha256s' in c and sha(b)!=c['range_sha256s'][i]:raise ValueError('range checksum')
                raw.append(b);rows.append(np.frombuffer(b,dtype='<f8').reshape(-1,6)[::c['step'],:3])
            if 'payload_sha256' in c and sha(b''.join(raw))!=c['payload_sha256']:raise ValueError('PPM payload checksum')
            a=np.stack(rows)
            x=c['coordinate_transform']
            if x['reverse_xyz_to_zyx']:a=a[...,::-1]
            a=np.ascontiguousarray(a)-x['subtract_origin']
            np.save(p,a,allow_pickle=False)
        if sha(np.ascontiguousarray(a).tobytes())!=c['decoded_coordinate_sha256']:raise ValueError('decoded geometry checksum')
        print(k,'verified')
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data_dir');p.add_argument('--manifest',default=str(pathlib.Path(__file__).with_name('source_manifest.json')));p.add_argument('cases',nargs='*');a=p.parse_args()
    m=json.loads(pathlib.Path(a.manifest).read_text());build(a.data_dir,m,a.cases or list(m['cases']))
if __name__=='__main__':main()
