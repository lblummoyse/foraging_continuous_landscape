# Fig4: depletion of the food by the group. (a) stationary distribution, (b) foraging success against time
import sys
sys.path.insert(0, '../functions')

import numpy as np
import matplotlib.pyplot as plt
from params import *
from theory import get_chain_dep_fp, get_Omega_t_dep_fp
from landscape import phi
from plot import *

FIGSIZE = (6.3,2.5)
LY = np.array(LK_MARK)*h

# Simulations: run SimuFig4.py to generate the files
Lz = np.load('./files/Lz_fig4.npy')
Lt = np.load('./files/Lt_fig4.npy')
Rho = np.load('./files/Rho_fig4.npy')
Om_t = np.load('./files/Om_t_fig4.npy')
Om_t_se = np.load('./files/Om_t_se_fig4.npy')
Rho_se = np.load('./files/Rho_se_fig4.npy')
P0 = np.zeros(Kr-Kl+1); P0[0-Kl] = 0.5; P0[K0-Kl] = 0.5 # half of the foragers at Y=0, half at the second peak
OM0 = 0.5*(phi(0.0)+phi(K0*h)) # initial foraging success: undepleted food, half of the foragers at Y=0 and half at the second peak

fig,ax = plt.subplots(1,2,figsize=FIGSIZE,layout='constrained')
sites = np.arange(Kl,Kr+1) # lattice sites
keep = Lt<=T_PLOT_DEP
every = np.arange(0,keep.sum(),EVERY_PLOT)
for ig in range(len(LG)):
        [Y,dens] = get_chain_dep_fp(THETA_DEP,LG[ig],ELL) # theory, stationary distribution
        ax[0].plot(Y,dens,color=COLORS_G[ig],lw=LW)
        iz = np.round((sites*h-Lz[0])/DZ).astype(int)
        iY = np.round(LY/h).astype(int) - Kl
        ax[0].errorbar(sites[iY]*h,Rho[ig,iz][iY]*DZ/h,yerr=Rho_se[ig,iz][iY]*DZ/h,color=COLORS_G[ig],marker=MARKERS_G[ig],mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE,clip_on=False)
        [Lt_th,Om_th] = get_Omega_t_dep_fp(THETA_DEP,LG[ig],GAM,ELL,T_PLOT_DEP) # theory against time (mean field)
        ax[1].plot(np.concatenate([[0],Lt_th]),np.concatenate([[OM0],Om_th]),color=COLORS_G[ig],lw=LW)
        Lt_s = np.concatenate([[0],Lt[keep]])
        Om_s = np.concatenate([[OM0],Om_t[ig,keep]]) # foraging success, with the initial value
        se_s = np.concatenate([[0],Om_t_se[ig,keep]]) # standard errors, none at the initial time
        ev = np.arange(0,Lt_s.size,EVERY_PLOT)
        ax[1].errorbar(Lt_s[ev],Om_s[ev],yerr=se_s[ev],color=COLORS_G[ig],marker=MARKERS_G[ig],mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE)
ax[0].set_xlim(Zl-MARGIN_X,Zr+MARGIN_X)
ymax = ax[0].get_ylim()[1]
ax[0].set_ylim(-MARGIN_Y*ymax,ymax)
ax[0].set_xlabel(r'$Y$ (position)')
ax[0].set_ylabel(r'$P(Y)$ (stationary distribution)')
ax[1].set_xlim(0,T_PLOT_DEP)
ax[1].set_xlabel(r'$t$ (time)')
ax[1].set_ylabel(r'$\Omega(t)$ (foraging success)')
panel_letters(ax)
fig.legend(legend_handles(COLORS_G,MARKERS_G),[r'$g$ = '+str(g) for g in LG],loc='outside upper center',ncol=3,frameon=False,handlelength=1.8,columnspacing=1.6)
fig.savefig('./figures/Fig4.pdf',bbox_inches='tight')
plt.show()
