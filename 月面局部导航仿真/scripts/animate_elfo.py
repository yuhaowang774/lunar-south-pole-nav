"""18 second rotating view of the first GMAT day, positions in Luna BodyInertial."""
from pathlib import Path
from scipy.interpolate import CubicSpline
from PIL import Image,ImageDraw,ImageFont
import numpy as np, cv2,subprocess,math
root=Path(__file__).resolve().parents[1]
a=np.loadtxt(root/'data/animation_inertial.txt',skiprows=1)
pos=a[:,1:].reshape(-1,8,3)
fixed=np.loadtxt(root/'data/elfo8_moonfixed_60s_ep1.txt',skiprows=1)[:,1:].reshape(-1,8,3)
assert np.max(abs(np.linalg.norm(fixed,axis=2)-np.linalg.norm(pos,axis=2)))<.01
curve=CubicSpline(a[:,0],pos,axis=0)
n=1400; total=540
rng=np.random.default_rng(710)
out=root/'figures'
colors=[(52,227,199),(255,188,75)]
fonts=[ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',sz) for sz in [25,30,34,37]]
Y,X=np.mgrid[0:n,0:n].astype('f')
s=np.exp(-((X-675)**2+(Y-660)**2)/570000)
bg=np.uint8([3,8,16]+s[:,:,None]*[8,17,27])
for u,v,b in rng.integers(0,n,(750,3)):
 c=int(40+130*(b/n)**5);cv2.circle(bg,(u,v),1,(c,c,c+20),-1,cv2.LINE_AA)
del X,Y,s
R=1737.4; sc=.052; rad=round(R*sc)
Y,X=np.mgrid[-rad:rad+1,-rad:rad+1]/rad
Z=np.sqrt(np.maximum(0,1-X**2-Y**2))
rock=np.zeros_like(Z)
for k,sigma in [(6,.12),(15,.11),(48,.07),(150,.05)]:rock+=cv2.resize(rng.normal(0,sigma,(k,k)),Z.shape,interpolation=cv2.INTER_CUBIC)
for u,v,r in rng.random((140,3)):
 d=np.hypot(X-u*2+1,Y-v*2+1)/(.015+.12*r**4)
 rock+=.15*np.exp(-((d-1)*7)**2)-.13*np.exp(-(d*1.6)**2)
lum=np.clip((.2+.85*np.maximum(0,-.6*X-.56*Y+.6*Z))*(.79+rock),.07,1)
tex=np.uint8(lum[:,:,None]*[245,244,238]);inside=(X**2+Y**2<=1)
def panel(dr,x,y,c,t):
 dr.line((x,y,x+60,y),fill=c,width=5)
 dr.text((x+78,y),t,font=fonts[1],fill=c,anchor='lm')
def make(f):
 u=f/total;az=2*np.pi*u+.46;tilt=.24*np.cos(az)+.14
 sa,ca=np.sin(az),np.cos(az);st,ct=np.sin(tilt),np.cos(tilt)
 mat=np.array([[-sa,ca,0],[ca*st,sa*st,-ct],[ca*ct,sa*ct,st]]).T
 ctr=np.array([700,700])+np.array([0,0,6800])@mat[:,:2]*sc
 def proj(x):
  p=x@mat*sc;p[...,:2]+=ctr;return p
 img=bg.copy()
 for i in range(8):
  track=proj(pos[::3,i])
  mask=(np.linalg.norm(track[:,:2]-ctr,axis=1)<rad)&(track[:,2]<0)
  for path in np.split(track,np.where(np.diff(mask))[0]+1):
   if len(path)>1 and not (np.linalg.norm(path[0,:2]-ctr)<rad and path[0,2]<0):
    cv2.polylines(img,[np.int32(path[:,:2])],False,tuple(int(k*.79) for k in colors[i>=5]),2,cv2.LINE_AA)
 cx,cy=np.int32(ctr)
 region=img[cy-rad:cy+rad+1,cx-rad:cx+rad+1]
 region[inside]=tex[inside]
 for i in range(8):
  track=proj(pos[::2,i]);mask=(np.linalg.norm(track[:,:2]-ctr,axis=1)<=rad)&(track[:,2]>=0)
  if mask.any():cv2.polylines(img,[np.int32(track[mask,:2])],False,colors[i>=5],2,cv2.LINE_AA)
 p=proj(curve(u*86400)); im=Image.fromarray(img);dr=ImageDraw.Draw(im)
 panel(dr,40,48,colors[0],'A 面   Ω = 0°       S1–S5')
 panel(dr,40,99,colors[1],'B 面   Ω = 210°   S6–S8')
 dr.text((1350,46),'GMAT   /   月心惯性系',font=fonts[1],anchor='rm',fill='#e3ecfa')
 dr.text((1350,93),'2026-12-01   UTC',font=fonts[0],anchor='rm',fill='#abc0d8')
 dr.text((47,1343),'a = 9750 km     e = 0.772     i = 63.2°     ω = 90°',fill='#e0ebf4',font=fonts[1],anchor='lm')
 mins=round(u*1440)
 dr.text((1350,1339),f'{mins//60:02}:{mins%60:02}',fill='white',font=fonts[3],anchor='rm')
 dr.line((48,1380,1350,1380),fill='#304259',width=5)
 dr.line((48,1380,48+1302*u,1380),fill='#52e2ce',width=5)
 keep=[]
 for j,(x,y,z) in enumerate(p):
  if z<0 and np.linalg.norm([x-cx,y-cy])<rad:continue
  c=colors[j>=5]
  dr.line((x-21,y,x+21,y),fill='#b0c0d2',width=3)
  for dx in [-21,8]:
   dr.rectangle((x+dx,y-6,x+dx+13,y+6),fill='#316fb6',outline=c,width=2)
   dr.line((x+dx+6,y-5,x+dx+6,y+5),fill='white')
  dr.rounded_rectangle((x-6,y-9,x+6,y+9),radius=2,fill=c,outline='white',width=2)
  for dx,dy in [(0,-32),(0,32),(50,0),(-50,0),(45,-31),(-45,32),(0,62),(0,-62),(70,30),(-70,30)]:
   xx,yy=x+dx,y+dy
   if yy<135 or yy>1295 or xx<34 or xx>1366:continue
   if all(abs(xx-A)>55 or abs(yy-B)>30 for A,B in keep) and all(abs(xx-A)>45 or abs(yy-B)>28 for A,B,_ in p):break
  keep.append((xx,yy))
  dr.text((xx,yy),'S'+str(j+1),anchor='mm',font=fonts[1],fill=c,stroke_width=3,stroke_fill='#061223')
 return im
if __name__=='__main__':
 mp=out/'elfo_3d_rotation_loop.mp4'
 pipe=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1400x1400','-r','30','-i','-','-c:v','libx264','-crf','17','-threads','5','-pix_fmt','yuv420p','-movflags','+faststart',str(mp)],stdin=subprocess.PIPE)
 for f in range(total):
  im=make(f)
  if f==0:im.save(out/'elfo_poster.jpg',quality=97)
  pipe.stdin.write(im.tobytes())
 pipe.stdin.close()
 assert pipe.wait()==0
