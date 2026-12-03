# Fig2: one decision, use of space and foraging success. Lines: exact theory (theory.py), markers: simulations (SimuFig2.py)
import sys
sys.path.insert(0, '../functions')

import numpy as np
import matplotlib.pyplot as plt
from params import *
from landscape import phi
from theory import get_window, get_chain, get_Omega
from plot import *

FIGSIZE = (6.7,5.2)
PHIMAX_TEXT = (0.31,3.37)
LY = np.array(LK_MARK)*h
Yg = np.linspace(Zl,Zr,N_YG)
Lbg = np.linspace(min(LB),max(LB),N_BG) # values of b for the theory

# Simulations: run SimuFig2.py to generate the files
Pip = np.load('./files/Pip_fig2.npy')
T = np.load('./files/T_fig2.npy')
Hist = np.load('./files/Hist_fig2.npy')
Om = np.load('./files/Om_fig2.npy')
Omse = np.load('./files/Omse_fig2.npy')
Pipse = np.load('./files/Pipse_fig2.npy')
Tse = np.load('./files/Tse_fig2.npy')
Hse = np.load('./files/Hse_fig2.npy')

# Fig2: (a) probability of stepping up, (b) mean decision time, (c) stationary distribution, (d) foraging success against b
fig,ax = plt.subplots(2,2,figsize=FIGSIZE,layout='constrained')
ax = ax.ravel()
for ith in range(len(LTH_FIG2)):
        theta = LTH_FIG2[ith] # threshold
        [pip,_,Tth] = get_window(phi,Yg,theta) # exact probability and decision time
        [Y,P,rho] = get_chain(theta) # exact stationary distribution
        ax[0].plot(Yg,pip,color=COLORS_TH[ith],lw=LW)
        ax[0].errorbar(LY,Pip[ith,:],yerr=Pipse[ith,:],color=COLORS_TH[ith],marker=MARKERS_TH[ith],mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE,clip_on=False)
        ax[1].plot(Yg,Tth,color=COLORS_TH[ith],lw=LW)
        ax[1].errorbar(LY,T[ith,:],yerr=Tse[ith,:],color=COLORS_TH[ith],marker=MARKERS_TH[ith],mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE,clip_on=False)
        ax[2].plot(Y,rho/h,color=COLORS_TH[ith],lw=LW)
        iY = np.round(LY/h).astype(int) - Kl
        ax[2].errorbar(LY,Hist[ith,iY]/h,yerr=Hse[ith,iY]/h,color=COLORS_TH[ith],marker=MARKERS_TH[ith],mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE,clip_on=False)
        ax[3].plot(Lbg,[get_Omega(theta,b) for b in Lbg],color=COLORS_TH[ith],lw=LW)
        ax[3].errorbar(LB,Om[ith,:],yerr=Omse[ith,:],color=COLORS_TH[ith],marker=MARKERS_TH[ith],mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE)
ax[0].axhline(0.5,color=COLOR_GREY,lw=0.6)
ax[3].plot(Lbg,PHI_BASE+PHI_AMP+Lbg,color='0.55',lw=LW_THIN,ls='--')
ax[3].text(PHIMAX_TEXT[0],PHIMAX_TEXT[1],r'$\phi_{\max}$',color='0.4',fontsize=FONT_LEGEND)
ymax = ax[2].get_ylim()[1]
ax[2].set_ylim(-MARGIN_Y*ymax,ymax)
for a in ax[:3]:
        a.set_xlim(Zl-MARGIN_X,Zr+MARGIN_X)
        a.set_xlabel(r'$Y$ (position)')
ax[0].set_ylabel(r'$\pi_+(Y)$ (step-up probability)')
ax[1].set_ylabel(r'$T(Y)$ (mean residence time)')
ax[2].set_ylabel(r'$P(Y)$ (stationary distribution)')
ax[3].set_xlabel(r'$b$ (valley-depth parameter)')
ax[3].set_ylabel(r'$\Omega$ (foraging success)')
panel_letters(ax)
fig.legend(legend_handles(COLORS_TH,MARKERS_TH),[r'$\theta$ = '+str(th) for th in LTH_FIG2],loc='outside upper center',ncol=3,frameon=False,handlelength=1.8,columnspacing=1.6)
fig.savefig('./figures/Fig2.pdf',bbox_inches='tight')
plt.show()
