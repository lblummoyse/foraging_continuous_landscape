# Fig5: two dimensions. (a) landscape, (b) stationary distribution, (c,d) foraging success against selectivity and exploration diffusivity (mobility in SFig1.py)
# The 2D theory is approximate: Boltzmann law for the stationary distribution, lattice diffusion with Boltzmann rates for finite times
import sys
sys.path.insert(0, '../functions')

import numpy as np
import matplotlib.pyplot as plt
from params import *
from landscape import phi2
from theory import get_Omega_2D, get_Omega_t_fp_2D
from plot import *

THETA_HIST = 0.1
N_LANDSCAPE = 300
N_LEVELS = 30
N_CONTOURS = 12
LEVELS_THEORY = [0.02,0.1,0.3,0.6]
FIGSIZE = (7.8,6.4)
XLIM_DY = (0,2.2)
LETTER_X_2D = -0.32
[Lth_beta,Lth_mu,Lth_DY,Lth] = get_thresholds()

# Simulations: run SimuFig5.py to generate the files
Hist = np.load('./files/Hist_fig5.npy')
Om = np.load('./files/Om_fig5.npy')
Omse = np.load('./files/Omse_fig5.npy')
Om_t = np.load('./files/Om_t_fig5.npy')

# Theory (the result is saved)
try: # use the saved theory if it exists
        Omg_st = np.load('./files/Omg_st_fig5.npy')
        Omg_t = np.load('./files/Omg_t_fig5.npy')
except FileNotFoundError: # otherwise compute it
        Omg_st = np.array([get_Omega_2D(th) for th in LTH_THEORY_2D]) # stationary theory
        Omg_t = np.array([get_Omega_t_fp_2D(th,LTM) for th in LTH_THEORY_2D])
        np.save('./files/Omg_st_fig5.npy',Omg_st)
        np.save('./files/Omg_t_fig5.npy',Omg_t)

fig = plt.figure(figsize=FIGSIZE)
outer = fig.add_gridspec(2,1,height_ratios=[1.1,1],hspace=0.38,left=0.1,right=0.97,top=0.97,bottom=0.08)
top = outer[0].subgridspec(1,5,width_ratios=[1,0.045,0.62,1,0.045],wspace=0.25)
bottom = outer[1].subgridspec(1,2,wspace=0.4)
ax0 = fig.add_subplot(top[0])
cb0 = fig.add_subplot(top[1])
ax1 = fig.add_subplot(top[3])
cb1 = fig.add_subplot(top[4])
ax = [fig.add_subplot(bottom[k]) for k in range(2)]

# Fig5A: landscape
z = np.linspace(Zl,Zr,N_LANDSCAPE)
Z1,Z2 = np.meshgrid(z,z)
f = phi2(Z1,Z2) # food
im0 = ax0.contourf(Z1,Z2,f,levels=np.linspace(f.min(),f.max(),N_LEVELS),cmap='viridis')
ax0.contour(Z1,Z2,f,levels=N_CONTOURS,colors='k',linewidths=0.35,alpha=0.5)
fig.colorbar(im0,cax=cb0,label=r'$\phi$ (food)')

# Fig5B: stationary distribution (colour: simulation, white contours: theory exp(beta*phi))
ith = Lth.index(THETA_HIST)
edges = np.linspace(Zl,Zr,N_BINS_2D+1) # edges of the histogram bins
centres = 0.5*(edges[1:]+edges[:-1]) # centres of the bins
area = (edges[1]-edges[0])**2 # area of a bin
X,Y = np.meshgrid(centres,centres,indexing='ij')
W = np.exp(get_selectivity(THETA_HIST)*(phi2(X,Y)-PHI_MAX)) # Boltzmann law
W /= W.sum() # normalisation
im1 = ax1.pcolormesh(edges,edges,(Hist[ith]/area).T,cmap='viridis',shading='flat',rasterized=True)
ax1.contour(centres,centres,(W/area).T,levels=np.array(LEVELS_THEORY)*(W/area).max(),colors='white',linewidths=1.0)
fig.colorbar(im1,cax=cb1,label=r'$P(Y)$ (stationary distribution)')
for a in [ax0,ax1]:
        a.set_aspect('equal')
        a.set_xlabel(r'$y_1$ (position)')
        a.set_ylabel(r'$y_2$ (position)')

# Fig5C,D: foraging success against beta and D_Y
for a,par,Lthp,label in [(ax[0],get_selectivity,Lth_beta,r'$\beta$ (selectivity)'),(ax[1],get_diffusivity,Lth_DY,r'$D_{\rm eff}$ (exploration diffusivity)')]:
        idx = [Lth.index(th) for th in Lthp]
        a.plot(par(LTH_THEORY_2D),Omg_st,color=COLOR_STAT,lw=LW)
        a.errorbar([par(th) for th in Lthp],Om[idx],yerr=Omse[idx],color=COLOR_STAT,marker=MARKER_STAT,mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE)
        for it in range(len(LTM)):
                a.plot(par(LTH_THEORY_2D),Omg_t[:,it],color=COLORS_T[it],lw=LW)
                a.errorbar([par(th) for th in Lthp],Om_t[idx,it,0],yerr=Om_t[idx,it,1],color=COLORS_T[it],marker=MARKERS_T[it],mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE)
        a.set_xlabel(label)
        a.set_ylabel(r'$\Omega$ (foraging success)')
ax[1].set_xlim(XLIM_DY[0],XLIM_DY[1])
ax[0].legend(legend_handles(COLORS_T+[COLOR_STAT],MARKERS_T+[MARKER_STAT]),[r'$t$ = '+str(int(t)) for t in LTM]+['stationary'],loc='upper left',frameon=False,handlelength=1.6,fontsize=FONT_LEGEND)
panel_letters([ax0,ax1]+ax,x=LETTER_X_2D)
fig.savefig('./figures/Fig5.pdf',bbox_inches='tight')
plt.show()
