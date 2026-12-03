# Fig6 (b,c): a corridor experiment. a: drawing of the set-up ; b: mean time to reach the richest site from the second site; c: probability to reach the richest site before the second site.
# Lines: theory (theory.py). Markers: simulations of the full model (SimuFig6.py)
import sys
sys.path.insert(0, '../functions')
import numpy as np
import matplotlib.pyplot as plt
from params import *
from landscape import phi
from plot import *
from theory import get_prob_diff, get_time_diff

FIGSIZE = (6.7,2.5)
Yg = np.linspace(Zl,Zr,N_YG)
Y0_FINE = np.linspace(0,K0*h,200) # release positions of the theory lines, from the richest site to the second richest site
Lth = np.linspace(min(LTH_T),max(LTH_T),30)
Tdf = np.array([get_time_diff(th) for th in Lth]) # mean time to the richest site, diffusion approximation
Psim = np.load('./files/exp_P.npy'); Tsim = np.load('./files/exp_T.npy')

fig,(axt,axp) = plt.subplots(1,2,figsize=FIGSIZE,layout='constrained')

# (c) probability to reach the richest site first, against the release site
for a,th in enumerate(LTH_P):
        axp.plot(Y0_FINE,get_prob_diff(th,Y0_FINE),color=COLORS_TH[a],lw=LW,label=r'$\theta=%g$'%th)
        axp.errorbar(np.array(LJ_P)*h,Psim[a,:,0],yerr=Psim[a,:,1],fmt=MARKERS_TH[a],color=COLORS_TH[a],ms=MS,mfc='none',mew=MEW,capsize=CAPSIZE)
axp.set_xlabel(r'$Y_0$ (release position)'); axp.set_ylabel('$\\Pi_{\\rm rich}$\n(probability to reach\nthe richest site first)')
axp.set_xlim(0,1.5); axp.set_ylim(-0.03,1.05)
leg = axp.legend(loc='upper right',frameon=False,fontsize=FONT_LEGEND,handlelength=1.6)

# (b) mean time to reach the richest site from the second site, against the threshold
axt.plot(Lth,Tdf,color='k',lw=LW)
axt.errorbar(LTH_T,Tsim[:,0],yerr=Tsim[:,1],fmt='o',color='k',ms=MS,mfc='none',mew=MEW,capsize=CAPSIZE)
axt.set_yscale('log'); axt.set_xlabel(r'$\theta$ (decision threshold)'); axt.set_ylabel(r'$\mathcal{T}$ (time to reach richest site)')
axt.set_xlim(0.04,0.21)
axt.text(-0.2,1.04,r'$(b)$',transform=axt.transAxes,fontsize=FONT_LETTER,va='bottom'); axp.text(-0.2,1.04,r'$(c)$',transform=axp.transAxes,fontsize=FONT_LETTER,va='bottom')
fig.savefig('./figures/Fig6bc.pdf',bbox_inches='tight')
