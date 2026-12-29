"""sheet.py out width  file:x0,y0,x1,y1 ...  -> crops side by side, same height"""
import sys
from PIL import Image
o,h=sys.argv[1],int(sys.argv[2]); L=[]
for a in sys.argv[3:]:
    f,b=a.rsplit(':',1); x0,y0,x1,y1=map(float,b.split(',')); im=Image.open(f).convert('RGB'); w=round(h*(x1-x0)/(y1-y0)); L.append(im.transform((w,h),Image.EXTENT,(x0,y0,x1,y1),Image.BICUBIC))
s=Image.new('RGB',(sum(i.width+6 for i in L),h),'red'); x=0
for i in L: s.paste(i,(x,0)); x+=i.width+6
s.save(o); print(o,s.size)
