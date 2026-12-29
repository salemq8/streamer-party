"""grid.py file x0 y0 x1 y1 zoom step out  -> enlarged piece of a drawing with a pixel grid"""
import sys
from PIL import Image, ImageDraw, ImageFont
f,x0,y0,x1,y1,z,st,o=sys.argv[1:9]; x0,y0,x1,y1,st=map(int,(x0,y0,x1,y1,st)); z=float(z); im=Image.open(f).convert('RGB').transform((round((x1-x0)*z),round((y1-y0)*z)),Image.EXTENT,(x0,y0,x1,y1),Image.BICUBIC); d=ImageDraw.Draw(im,'RGBA'); ft=ImageFont.load_default(12)
for x in range((x0+st-1)//st*st,x1,st): X=(x-x0)*z; d.line([(X,0),(X,im.height)],fill=(255,0,0,150 if x%(5*st)==0 else 70)); d.text((X+2,1),str(x),fill=(200,0,0),font=ft)
for y in range((y0+st-1)//st*st,y1,st): Y=(y-y0)*z; d.line([(0,Y),(im.width,Y)],fill=(0,0,255,150 if y%(5*st)==0 else 70)); d.text((1,Y+1),str(y),fill=(0,0,200),font=ft)
im.save(o); print(o,im.size)
