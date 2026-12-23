"""手本。学習のときだけ使い、作品には入れない。"""
import math
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
G=48; U=16; Z=G*U
CORAL=(236,92,74); ROSE=(247,150,130); CREAM=(255,232,205); DEEP=(112,24,58); GOLD=(247,178,62); INK=(34,14,44); TEAL=(28,140,138)
def new(): 
    im=Image.new('RGBA',(Z,Z),(0,0,0,0)); return im,ImageDraw.Draw(im)
def p(*xy): return [(x*U,y*U) for x,y in xy]
def dot(d,x,y,r,c,ry=None): ry=ry or r; d.ellipse([(x-r)*U,(y-ry)*U,(x+r)*U,(y+ry)*U],fill=c)
def spline(pts,n=16,closed=True):
    o=[];m=len(pts)
    for i in range(m if closed else m-1):
        g=lambda k:pts[k%m] if closed else pts[min(max(k,0),m-1)]
        a,b,c,e=g(i-1),g(i),g(i+1),g(i+2)
        for t in np.linspace(0,1,n,endpoint=False):
            o.append(tuple(.5*(2*b[k]+(c[k]-a[k])*t+(2*a[k]-5*b[k]+4*c[k]-e[k])*t*t+(3*b[k]-a[k]-3*c[k]+e[k])*t**3) for k in(0,1)))
    return o
def limb(d,pts,w0,w1,c):
    q=spline(pts,24,False)+[pts[-1]]
    for i,(x,y) in enumerate(q): dot(d,x,y,w0+(w1-w0)*i/len(q),c)
def cell():
    im,d=new(); dot(d,24,24,15,CORAL); dot(d,24,24,12.6,CREAM); dot(d,26.5,22,5.6,DEEP); dot(d,27.8,20.8,1.9,GOLD)
    for x,y,r in((16.5,27,1.7),(20,32,1.9),(29,32.5,1.6),(18,18,1.6)): dot(d,x,y,r,ROSE)
    return im
def fish():
    im,d=new()
    d.polygon(p(*spline([(34,24),(43,13),(41,24),(43,35)])),fill=DEEP)
    d.polygon(p(*spline([(18,17),(24,8.5),(31,13),(31,20)])),fill=DEEP); d.polygon(p(*spline([(20,30),(24,38),(29,34),(28,28)])),fill=DEEP)
    d.polygon(p(*spline([(4.5,24.5),(12,16.5),(23,14.5),(33,20),(38,24),(33,28.5),(23,33.5),(12,32)])),fill=CORAL)
    d.polygon(p(*spline([(6,27),(14,29),(24,28.5),(33,26),(24,33),(12,31.8)])),fill=CREAM)
    for x in(20.5,26,31): d.line(p(*spline([(x,18),(x+2,23.5),(x,28)],12,False)),fill=GOLD,width=int(1.7*U))
    dot(d,11.5,22,2.6,CREAM); dot(d,11.2,22,1.5,INK); return im
def newt():
    im,d=new()
    for s in(-1,1):
        limb(d,[(24,17),(24+s*7,15.5),(24+s*10,10.5)],2,1.5,CORAL); limb(d,[(24,28),(24+s*7,29),(24+s*10.5,34)],2.1,1.5,CORAL)
        for a,b in((s*10,10.5),(s*10.5,34)):
            up=-1 if b<20 else 1
            for k in(-1,0,1): limb(d,[(24+a,b),(24+a+k*2.4+s*.6,b+up*2.9)],1.0,.75,CORAL)
    limb(d,[(24,28),(24.5,35),(30,41),(37,41.5),(41,37)],4,.9,CORAL)
    d.polygon(p(*spline([(24,3.5),(29,8),(27.6,13),(29.2,22),(27.5,31),(24,34),(20.5,31),(18.8,22),(20.4,13),(19,8)])),fill=CORAL)
    for y in(14.5,19.5,24.5,29.5): dot(d,24,y,1.7,GOLD)
    dot(d,33,41.3,1,GOLD)
    for s in(-1,1): dot(d,24+s*3,8,1.35,INK)
    return im
def hand():
    im,d=new()
    limb(d,[(24.5,44),(24.5,34)],6,7,CORAL)
    for a in([(17.5,28),(14.6,18),(13,10)],[(22,26),(21.3,14),(21,5.5)],[(27,26),(28,15),(28.8,7)],[(31.3,29),(34,20),(36,13)]): limb(d,a,2.9,2.05,CORAL)
    limb(d,[(19,37),(12,32),(6.5,25.5)],3.6,2.1,CORAL)
    d.polygon(p(*spline([(16,27),(24,24.5),(33,28),(33.5,35),(30,41),(19,41),(15.5,35)])),fill=CORAL)
    for x,y in((13,9.8),(21,5.4),(28.8,6.9),(36,13),(6.6,25.6)): dot(d,x,y,1.45,CREAM)
    d.line(p(*spline([(19,40),(20.5,34),(18.5,30)],12,False)),fill=DEEP,width=int(1.1*U)); d.line(p(*spline([(18.5,31),(25,30.5),(31.5,32)],12,False)),fill=DEEP,width=int(1.1*U))
    return im
LID=spline([(3.5,25),(12,15.5),(24,11.5),(36,15.5),(44.5,25),(36,33.5),(24,36.5),(12,33.5)])
def eye(gx=0,gy=0):
    im,d=new(); d.polygon(p(*LID),fill=DEEP)
    m=Image.new('L',(Z,Z),0); inner=[(24+(x-24)*.89,24.2+(y-24.2)*.81) for x,y in LID]; ImageDraw.Draw(m).polygon(p(*inner),fill=255)
    e,c=new(); c.rectangle([0,0,Z,Z],fill=CREAM); x,y=24+gx*7,24+gy*3.6
    dot(c,x,y,8.4,TEAL); dot(c,x,y,6.4,GOLD); dot(c,x,y,4.3,INK); dot(c,x+2,y-2.4,1.5,CREAM); im.paste(e,(0,0),m); return im
def shut():
    im,d=new(); d.polygon(p(*LID),fill=CORAL); 
    limb(d,[(5,26.5),(13,31.5),(24,33.6),(35,31.5),(43,26.5)],1.2,1.2,DEEP)
    d.line(p(*spline([(10,20.5),(17,17),(24,15.8),(31,17),(38,20.5)],12,False)),fill=ROSE,width=int(1.6*U)); return im
def arr(im):
    a=np.asarray(im,np.float32)/255; a=a.copy(); a[...,:3]*=a[...,3:]
    return a.reshape(G,U,G,U,4).mean((1,3)).transpose(2,0,1)
FORMS=[cell,fish,newt,hand,eye,shut]
if __name__=='__main__':
    ims=[f() for f in FORMS]+[eye(-1,-1),eye(1,1)]
    s=Image.new('RGB',(4*300,600),(247,240,232))
    for i,im in enumerate(ims):
        a=arr(im).transpose(1,2,0); rgb=a[...,:3]+(1-a[...,3:])*np.array([247,240,232])/255
        s.paste(Image.fromarray((rgb.clip(0,1)*255).astype('uint8')).resize((288,288),0),((i%4)*300+6,i//4*300+6))
    s.save('targets.png')
