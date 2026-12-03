# SFig1: foraging success against the mobility mu = h/theta (supplementary). (a) 1D, (b) 2D
# Same data as Fig3 and Fig5: the mobility is a function of the threshold, mu = beta*D_Y
import sys
sys.path.insert(0, '../functions')

import numpy as np
import matplotlib.pyplot as plt
from params import *
from landscape import phi
from theory import get_chain, get_Omega_t_fp
from plot import *

FIGSIZE = (5.0,2.6)
[Lth_beta,Lth_mu,Lth_DY,Lth] = get_thresholds()
ith = [Lth.index(th) for th in Lth_mu] # indices of these thresholds in the list of all thresholds

# Simulations: run SimuFig3.py and SimuFig5.py to generate the files
Om_t = np.load('./files/Om_t_fig3.npy')
Om_st = np.load('./files/Om_st_fig3.npy')
Om_t2 = np.load('./files/Om_t_fig5.npy')
Om2 = np.load('./files/Om_fig5.npy')
Omse2 = np.load('./files/Omse_fig5.npy')
Omg_st2 = np.load('./files/Omg_st_fig5.npy')
Omg_t2 = np.load('./files/Omg_t_fig5.npy')

# Theory in 1D
Omg_st = [float(np.sum(get_chain(th,boltz=True)[2]*phi(get_chain(th,boltz=True)[0]))) for th in LTH_THEORY] # stationary theory: Boltzmann law
Omg_t = np.array([get_Omega_t_fp(th,LTM) for th in LTH_THEORY])

fig,ax = plt.subplots(1,2,figsize=FIGSIZE,layout='constrained')
for a,Lg,Gst,Gt,Ost,Ot,Ose in [(ax[0],LTH_THEORY,Omg_st,Omg_t,Om_st[ith],Om_t[ith],None),(ax[1],LTH_THEORY_2D,Omg_st2,Omg_t2,Om2[ith],Om_t2[ith],Omse2[ith])]:
        mu = [get_mobility(th) for th in Lg] # mobility of the theory thresholds
        a.plot(mu,Gst,color=COLOR_STAT,lw=LW)
        if Ose is None: # 1D: no error bar on the stationary value
                a.plot([get_mobility(th) for th in Lth_mu],Ost,color=COLOR_STAT,marker=MARKER_STAT,mfc='none',ms=MS,mew=MEW,ls='None')
        else: # 2D: with error bar
                a.errorbar([get_mobility(th) for th in Lth_mu],Ost,yerr=Ose,color=COLOR_STAT,marker=MARKER_STAT,mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE)
        for it in range(len(LTM)):
                a.plot(mu,Gt[:,it],color=COLORS_T[it],lw=LW)
                a.errorbar([get_mobility(th) for th in Lth_mu],Ot[:,it,0],yerr=Ot[:,it,1],color=COLORS_T[it],marker=MARKERS_T[it],mfc='none',ms=MS,mew=MEW,ls='None',capsize=CAPSIZE)
        a.set_xlabel(r'$\mu$ (mobility)')
        a.set_ylabel(r'$\Omega$ (foraging success)')
ax[0].legend(legend_handles(COLORS_T+[COLOR_STAT],MARKERS_T+[MARKER_STAT]),[r'$t$ = '+str(int(t)) for t in LTM]+['stationary'],loc='upper right',frameon=False,handlelength=1.6,fontsize=FONT_LEGEND)
panel_letters(ax)
fig.savefig('./figures/SFig1.pdf',bbox_inches='tight')
plt.show()
