# Fig1: the model. (a) one decision, the variable x leaves the window; (b) the step of length h on the food landscape
import sys
sys.path.insert(0, '../functions')

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from params import *
from landscape import phi, dphi
from plot import *

THETA_EX = 0.2 # threshold of the example
Y_EX = 0.62 # position of the example
DT_EX = 1e-4 # time step of the example
SEED_EX = 11
N_TRIAL = 400 # maximal number of trials to find a readable example
N_MAX = 20000 # maximal number of time steps of one trial
N_MIN = 300 # minimal number of time steps of a readable example
N_BACK = 6 # number of successive positions shown in Fig1B
N_Z = 800 # points of the landscape curve
COLOR_X = '#0072B2'
LW_TRACE = 1.1
COLOR_START = '#D55E00'
FIGSIZE = (6.3,2.7)
WIDTHS = [1,1.35]
CMAP = 'plasma'
LW_LAND = 2.2
PAD_CMAP = 0.6
rng = np.random.default_rng(SEED_EX)

# Example of a decision that ends at the lower edge (repeated until it lasts long enough to be readable)
for na in range(N_TRIAL):
        x = [0.0] # decision variable, starts at 0
        while abs(x[-1])<THETA_EX and len(x)<N_MAX:
                x.append(x[-1] + dphi(Y_EX+x[-1])*DT_EX + np.sqrt(2*D*DT_EX)*rng.standard_normal())
        if x[-1]<=-THETA_EX and len(x)>N_MIN: # lower edge and long enough
                break
t = np.arange(len(x))*DT_EX

fig = plt.figure(figsize=FIGSIZE,layout='constrained')
grid = fig.add_gridspec(1,2,width_ratios=WIDTHS)
ax0 = fig.add_subplot(grid[0,0])
ax1 = fig.add_subplot(grid[0,1])

# Fig1A: decision variable and the two edges of the window
ax0.plot(t,x,color=COLOR_X,lw=LW_TRACE)
for edge in [THETA_EX,-THETA_EX]:
        ax0.axhline(edge,color='k',ls='--',lw=LW_THIN)
ax0.axvline(t[-1],color=COLOR_GREY,lw=LW_THIN)
ax0.set_xlim(-0.01*t[-1],1.15*t[-1])
ax0.set_ylim(-1.25*THETA_EX,1.25*THETA_EX)
ax0.set_yticks([-THETA_EX,0,THETA_EX])
ax0.set_yticklabels([r'$-\theta$','0',r'$\theta$'])
ax0.set_xlabel(r'$t$ (time)')
ax0.set_ylabel(r'$x$ (decision variable)')

# Fig1B: food landscape coloured by food, successive positions after steps of length h, and the scale bar h
z = np.linspace(Zl,Zr,N_Z)
f = phi(z)
segments = np.stack([np.c_[z[:-1],f[:-1]],np.c_[z[1:],f[1:]]],axis=1) # small segments of the curve
line = LineCollection(segments,cmap=CMAP,lw=LW_LAND)
line.set_array(f[:-1])
line.set_clim(f.min()-PAD_CMAP,f.max())
ax1.add_collection(line)
Ys = Y_EX - h*np.arange(N_BACK)
fs = phi(Ys)
ax1.scatter(Ys[1:],fs[1:],s=14,c=fs[1:],cmap=CMAP,vmin=f.min()-PAD_CMAP,vmax=f.max(),zorder=5,edgecolor='k',linewidth=0.4)
base = fs[0] - 0.9
for y in Ys[:2]:
        ax1.plot([y,y],[base,phi(y)],color='0.45',lw=0.7,ls=':',zorder=1)
        ax1.plot([y,y],[base-0.04,base+0.04],color='k',lw=LW_THIN,zorder=3)
ax1.plot([Ys[1],Ys[0]],[base,base],color='k',lw=LW_THIN,zorder=3)
ax1.text(0.5*(Ys[0]+Ys[1]),base-0.08,r'$h$',ha='center',va='top',fontsize=10)
ax1.annotate('',xy=(Ys[3]+0.02,fs[3]+0.45),xytext=(Ys[0]+0.12,fs[0]+0.85),arrowprops=dict(arrowstyle='->',lw=LW_THIN))
ax1.text(Ys[1]+0.32,fs[1]+0.75,'time',fontsize=FONT,ha='center')
ax1.scatter(Ys[:1],fs[:1],s=42,color=COLOR_START,zorder=6)
ax1.set_xlim(Zl-MARGIN_X,Zr+MARGIN_X)
ax1.set_ylim(f.min()-0.9,f.max()+0.4)
ax1.set_xlabel(r'$Y$ (position)')
ax1.set_ylabel(r'$\phi$ (food landscape)')

panel_letters([ax0,ax1])
fig.savefig('./figures/Fig1.pdf',bbox_inches='tight')
plt.show()
