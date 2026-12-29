"""sheet3.py prefix "views" out.png [cut] [scale] : joins the pictures of quick.sh"""
import sys
from PIL import Image
p,vs,o=sys.argv[1:4]; cut=float(sys.argv[4]) if len(sys.argv)>4 else 1; k=float(sys.argv[5]) if len(sys.argv)>5 else .75
a=[Image.open(f'{p}_{v}.png') for v in vs.split()]; a=[i.crop((0,0,i.width,int(i.height*cut))) for i in a]; W=max(i.width for i in a); H=sum(i.height for i in a); s=Image.new('RGB',(W,H),'white'); y=0
for i in a: s.paste(i,(0,y)); y+=i.height
s.resize((int(W*k),int(H*k)),Image.LANCZOS).save(o); print(o,int(W*k),int(H*k))
