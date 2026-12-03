# Simulations of Fig5: 2D landscape, stationary distribution and foraging success. Slow: results saved in ./files and loaded by Fig5.py
import sys
sys.path.insert(0, '../functions')

import numpy as np
from params import *
from simu import Simu2D
from ckpt import cached
[Lth_beta,Lth_mu,Lth_DY,Lth] = get_thresholds() # thresholds of Fig5C-E

# Recording
Hist = np.zeros((len(Lth),N_BINS_2D,N_BINS_2D)) # stationary distribution
Om = np.zeros(len(Lth)) # stationary foraging success
Omse = np.zeros(len(Lth)) # its standard error
Om_t = np.zeros((len(Lth),len(LTM),2)) # finite-time foraging success: mean and standard error

for ith in range(len(Lth)): # loop over the thresholds
        theta = Lth[ith] # threshold
        [tf,tburn] = get_duration(theta,2) # duration and burn-in of the stationary simulation (2D)
        print('theta=',theta) # follow the progress
        [Hist[ith],Wm,_] = cached('f5_st_%d'%ith,lambda: Simu2D(theta,N_FORAGERS,0,tf,tburn,[],SEED)) # stationary simulation
        Om[ith] = np.mean(Wm) # foraging success: mean over the foragers
        Omse[ith] = np.std(Wm)/np.sqrt(N_FORAGERS) # standard error
        [_,_,Om_t[ith]] = cached('f5_fin_%d'%ith,lambda: Simu2D(theta,N_FINITE,1,max(LTM),max(LTM),LTM,SEED)) # finite time: all foragers start at the second peak

np.save('./files/Hist_fig5.npy',Hist)
np.save('./files/Om_fig5.npy',Om)
np.save('./files/Omse_fig5.npy',Omse)
np.save('./files/Om_t_fig5.npy',Om_t)
