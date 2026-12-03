# Simulations of Fig2: single decisions (Fig2A,B), stationary distribution (Fig2C) and foraging success against b (Fig2D)
# Slow: the results are saved in ./files and loaded by Fig2.py
import sys
sys.path.insert(0, '../functions')

import numpy as np
from params import *
from simu import Simu, SimuCycle
from ckpt import cached

LY = np.array(LK_MARK)*h # positions of the markers (evenly spaced)

# Recording (one row per threshold)
Pip = np.zeros((len(LTH_FIG2),len(LY))) # probability to step up, single decisions
T = np.zeros((len(LTH_FIG2),len(LY))) # mean decision time, single decisions
Pipse = np.zeros((len(LTH_FIG2),len(LY))) # standard error of the probability
Tse = np.zeros((len(LTH_FIG2),len(LY))) # standard error of the decision time
Hse = np.zeros((len(LTH_FIG2),Kr-Kl+1)) # standard error of the stationary distribution
Hist = np.zeros((len(LTH_FIG2),Kr-Kl+1)) # stationary distribution
Om = np.zeros((len(LTH_FIG2),len(LB))) # foraging success for each b
Omse = np.zeros((len(LTH_FIG2),len(LB))) # its standard error

for ith in range(len(LTH_FIG2)): # loop over the thresholds
        theta = LTH_FIG2[ith] # threshold
        [tf,tburn] = get_duration(theta) # duration and burn-in of the simulations
        print('theta=',theta) # follow the progress
        for iY in range(len(LY)): # Fig2A and Fig2B: one decision at a fixed position, no step is made
                [Pip[ith,iY],_,T[ith,iY],Pipse[ith,iY],Tse[ith,iY]] = cached('f2_cyc_%d_%d'%(ith,iY),lambda: SimuCycle(theta,LY[iY],N_CYCLE,SEED)) # probability of the upper edge and mean decision time
        for ib in range(len(LB)): # Fig2C and Fig2D: stationary simulations for each valley depth
                [H,Wm,_,Hs] = cached('f2_st_%d_%d'%(ith,ib),lambda: Simu(theta,LB[ib],N_FORAGERS,0,tf,tburn,[],SEED,N_BLOCK)) # time-averaged food of each forager and standard error of the distribution
                if LB[ib]==b0: # Fig2C: stationary distribution of the default landscape
                        Hist[ith,:] = H # keep the distribution
                        Hse[ith,:] = Hs # and its standard error
                Om[ith,ib] = np.mean(Wm) # foraging success: mean over the foragers
                Omse[ith,ib] = np.std(Wm)/np.sqrt(N_FORAGERS) # standard error

np.save('./files/Pip_fig2.npy',Pip)
np.save('./files/T_fig2.npy',T)
np.save('./files/Pipse_fig2.npy',Pipse)
np.save('./files/Tse_fig2.npy',Tse)
np.save('./files/Hse_fig2.npy',Hse)
np.save('./files/Hist_fig2.npy',Hist)
np.save('./files/Om_fig2.npy',Om)
np.save('./files/Omse_fig2.npy',Omse)
