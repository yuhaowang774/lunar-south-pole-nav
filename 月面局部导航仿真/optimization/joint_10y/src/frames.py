from common import *
# Earth coordinates and frame rotation sampled in the same axes as the test particles
s=script('frames',[.72,57.482988,90,0,45],deg=4,srp=False,days=35,step=3000,tol=1e-9)
s=s.replace('NavSat.MoonInertial.X, NavSat.MoonInertial.Y, NavSat.MoonInertial.Z, NavSat.MoonInertial.VX, NavSat.MoonInertial.VY, NavSat.MoonInertial.VZ, NavSat.ElfoMoonFixed.X, NavSat.ElfoMoonFixed.Y, NavSat.ElfoMoonFixed.Z','Earth.MoonInertial.X, Earth.MoonInertial.Y, Earth.MoonInertial.Z, Sun.MoonInertial.X, Sun.MoonInertial.Y, Sun.MoonInertial.Z, Earth.ElfoMoonFixed.X, Earth.ElfoMoonFixed.Y, Earth.ElfoMoonFixed.Z, Sun.ElfoMoonFixed.X, Sun.ElfoMoonFixed.Y, Sun.ElfoMoonFixed.Z')
(root/'frames.script').write_text(s)
with (root/'frames.run').open('w') as f:subprocess.run([GMAT,'-l',root/'frames.log','-r',root/'frames.script'],cwd=GMAT.parent,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
print(Path('frames.run').read_text()[-850:])
r=np.loadtxt('frames.txt',skiprows=1)
n=np.cross(r[:-1,1:4],r[1:,1:4]).mean(0)
n/=np.linalg.norm(n)
print('normal',n, np.degrees(np.arccos(n[2])),np.degrees(np.arctan2(n[0],-n[1]))%360)
