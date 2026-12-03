# Simulations of Fig3: drift measured on single decisions (Fig3A) and foraging success at finite times and at equilibrium (Fig3B-D)
# Very slow (long serial loops): the results are saved in ./files and loaded by Fig3.py
import sys
sys.path.insert(0, '../functions')

import numpy as np
from params import *
from landscape import phi
from simu import Simu, SimuCycle
from ckpt import cached
[Lth_beta,Lth_mu,Lth_DY,Lth] = get_thresholds() # thresholds of Fig3B-D

LY = np.linspace(Zl+Y_MARGIN,Zr-Y_MARGIN,N_Y_CYCLE) # positions of the single decisions

# Recording
Pip = np.zeros((len(LTH_FIG2),len(LY))) # probability to step up, single decisions
T = np.zeros((len(LTH_FIG2),len(LY))) # mean decision time, single decisions
Om_t = np.zeros((len(Lth),len(LTM),2)) # finite time: mean and standard error
Om_st = np.zeros(len(Lth)) # stationary

for ith in range(len(LTH_FIG2)): # Fig3A: drift measured on single decisions
        print('theta=',LTH_FIG2[ith]) # follow the progress
        for iY in range(len(LY)): # loop over the positions
                [Pip[ith,iY],_,T[ith,iY],_,_] = cached('f3_cyc_%d_%d'%(ith,iY),lambda: SimuCycle(LTH_FIG2[ith],LY[iY],N_CYCLE,SEED)) # probability of the upper edge and mean decision time

for ith in range(len(Lth)): # Fig3B-D: foraging success, once for each threshold of the three panels
        theta = Lth[ith] # threshold
        [tf,tburn] = get_duration(theta) # duration and burn-in of the stationary simulation
        print('theta=',theta) # follow the progress
        [_,_,Om_t[ith,:,:]] = cached('f3_fin_%d'%ith,lambda: Simu(theta,b0,N_FINITE,1,max(LTM),max(LTM),LTM,SEED)) # finite time: all foragers start at the second peak
        [Hist,_,_] = cached('f3_st_%d'%ith,lambda: Simu(theta,b0,N_FORAGERS,0,tf,tburn,[],SEED)) # stationary distribution
        Om_st[ith] = np.sum(Hist*phi(np.arange(Kl,Kr+1)*h)) # food averaged over the stationary distribution

np.save('./files/Pip_fig3.npy',Pip)
np.save('./files/T_fig3.npy',T)
np.save('./files/Om_t_fig3.npy',Om_t)
np.save('./files/Om_st_fig3.npy',Om_st)
