# Fig3: effective food landscape (a) and foraging success against selectivity and exploration diffusivity (b,c). The mobility is in SFig1.py
# Lines: theory of the diffusion description (drift mu*phi', Boltzmann law, lattice diffusion at finite time). Markers: simulations (SimuFig3.py)
import sys
sys.path.insert(0, '../functions')

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from params import *
from landscape import phi
from theory import get_chain, get_Omega_t_fp
from plot import *

FIGSIZE = (7.2,2.6)
PHI_TEXT = (0.22,3.62)
LW_LAND = 5.0
YLIM_EFF = (0,4.3)
PHIMAX_TEXT_X = 0.02
N_FINE = 300
XLIM_DY = (0,2.2)
[Lth_beta,Lth_mu,Lth_DY,Lth] = get_thresholds()
LY = np.linspace(Zl+Y_MARGIN,Zr-Y_MARGIN,N_Y_CYCLE) # positions of the single decisions
LYm = np.array(LK_MARK)*h
Yg = np.linspace(Zl,Zr,N_YG)
inside = (Yg>=LY[0])&(Yg<=LY[-1])

# Simulations: run SimuFig3.py to generate the files
Pip = np.load('./files/Pip_fig3.npy')
T = np.load('./files/T_fig3.npy')
Om_t = np.load('./files/Om_t_fig3.npy')
Om_st = np.load('./files/Om_st_fig3.npy')

fig,ax = plt.subplots(1,3,figsize=FIGSIZE,layout='constrained')

# Fig3A: effective food of the diffusion description, the integral of the drift mu*phi' (mu = h/theta), centred on the mean of phi; markers: integral of the drift measured on single decisions
ax[0].plot(Yg,phi(Yg),color=COLOR_LANDSCAPE,lw=LW_LAND,solid_capstyle='round',zorder=0)
ax[0].text(PHI_TEXT[0],PHI_TEXT[1],r'$\phi$',color='0.35',fontsize=FONT_LABEL,ha='left',va='center')
for ith in range(len(LTH_FIG2)):
        mu = get_mobility(LTH_FIG2[ith]) # mobility h/theta
        PHI_MEAN = phi(Yg[inside]).mean() # mean of the landscape over the window, level of the effective landscapes
        ax[0].plot(Yg,PHI_MEAN+mu*(phi(Yg)-PHI_MEAN),color=COLORS_TH[ith],lw=LW)
        drift_sim = h*(2*Pip[ith,:]-1)/T[ith,:] # drift measured on single decisions (pi_- = 1-pi_+)
        prim = CubicSpline(LY,drift_sim).antiderivative() # its integral with a cubic spline
        fine = np.linspace(LY[0],LY[-1],N_FINE)
        ax[0].plot(LYm,PHI_MEAN+(prim(LYm)-prim(LY[0]))-np.mean(prim(fine)-prim(LY[0])),color=COLORS_TH[ith],marker=MARKERS_TH[ith],mfc='none',ms=MS,mew=MEW,ls='None',clip_on=False)
ax[0].set_xlim(Zl-MARGIN_X,Zr+MARGIN_X)
ax[0].set_ylim(YLIM_EFF[0],YLIM_EFF[1])
ax[0].set_xlabel(r'$Y$ (position)')
ax[0].set_ylabel(r'$\phi_{\rm eff}(Y)$ (effective food)')
ax[0].legend(legend_handles(COLORS_TH,MARKERS_TH),[r'$\theta$ = '+str(th) for th in LTH_FIG2],loc='upper right',frameon=False,handlelength=1.6,fontsize=FONT_LEGEND)

# Fig3B,C: foraging success against beta and D_Y
Omg_st = [float(np.sum(get_chain(th,boltz=True)[2]*phi(get_chain(th,boltz=True)[0]))) for th in LTH_THEORY] # stationary theory: Boltzmann law
Omg_t = np.array([get_Omega_t_fp(th,LTM) for th in LTH_THEORY])
for a,par,Lthp,label in [(ax[1],get_selectivity,Lth_beta,r'$\beta$ (selectivity)'),(ax[2],get_diffusivity,Lth_DY,r'$D_{\rm eff}$ (exploration diffusivity)')]:
        ith = [Lth.index(th) for th in Lthp]
        a.plot(par(LTH_THEORY),Omg_st,color=COLOR_STAT,lw=LW)
        a.plot([par(th) for th in Lthp],Om_st[ith],color=COLOR_STAT,marker=MARKER_STAT,mfc='none',ms=MS,mew=MEW,ls='None')
        for it in range(len(LTM)):
                a.plot(par(LTH_THEORY),Omg_t[:,it],color=COLORS_T[it],lw=LW)
                a.errorbar([par(th) for th in Lthp],Om_t[ith,it,0],yerr=Om_t[ith,it,1],color=COLORS_T[it],marker=MARKERS_T[it],mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE)
        a.axhline(PHI_BASE+PHI_AMP+b0,color='0.55',lw=LW_THIN,ls='--')
        a.set_ylim(top=PHI_BASE+PHI_AMP+b0+0.1)
        a.text(PHIMAX_TEXT_X,PHI_BASE+PHI_AMP+b0,r'$\phi_{\max}$',color='0.4',fontsize=FONT_LEGEND,va='bottom',transform=a.get_yaxis_transform())
        a.set_xlabel(label)
        a.set_ylabel(r'$\Omega$ (foraging success)')
ax[2].set_xlim(XLIM_DY[0],XLIM_DY[1])
fig.legend(legend_handles(COLORS_T+[COLOR_STAT],MARKERS_T+[MARKER_STAT]),[r'$t$ = '+str(int(t)) for t in LTM]+['stationary'],loc='outside upper center',ncol=3,frameon=False,handlelength=1.8,columnspacing=1.6)
panel_letters(ax)
fig.savefig('./figures/Fig3.pdf',bbox_inches='tight')
plt.show()
