import json, subprocess, re, numpy as np, sys
sys.argv=['x']; exec(open('notebook/sections/s00_setup.py').read().split('ADOPT_CSV')[0])
import math
exec(open('notebook/sections/s03_photo_features.py').read().split('paw = pd.read_csv')[0])
r=np.random.default_rng(3)
cases=[]
for k in range(5):
    h,w=r.integers(60,256), r.integers(60,256)
    a=(r.random((h,w,3))*255).astype(np.uint8)
    if k==1: a[:]=  (a*0.2).astype(np.uint8)
    W,H=int(w*3),int(h*3)
    py=photo_features_from_rgb(a.astype(np.float64)/255,W,H)
    rgba=np.concatenate([a,np.full((h,w,1),255,np.uint8)],-1).ravel().tolist()
    cases.append({"d":rgba,"w":int(w),"h":int(h),"W":W,"H":H,"py":py})
json.dump(cases,open('/tmp/cases.json','w'))
src=open('app/index.src.html').read()
fn=re.search(r'function featuresFromPixels[\s\S]*?\n}\n',src).group(0)
open('/tmp/t.js','w').write(fn+"""
const cs=require('/tmp/cases.json');let mx=0;
for(const c of cs){const js=featuresFromPixels(c.d,c.w,c.h,c.W,c.H);js.forEach((v,i)=>{mx=Math.max(mx,Math.abs(v-c.py[i]))});}
console.log('max abs diff JS vs Python:',mx);""")
print(subprocess.run(['node','/tmp/t.js'],capture_output=True,text=True))
