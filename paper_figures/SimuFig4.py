# Simulations of Fig4: foragers that deplete the food they share. Results saved in ./files and loaded by Fig4.py
import sys
sys.path.insert(0, '../functions')

import numpy as np
from params import *
from simu import SimuDep

[tf,tburn] = get_duration(THETA_DEP) # duration and burn-in of the simulation
tavg = tf-tburn # the stationary distribution is the average after the burn-in

# Recording
Lz = np.arange(Z_MIN,Z_MAX+DZ/2,DZ) # grid of positions
Rho = np.zeros((len(LG),len(Lz))) # density of foragers
Om = np.zeros(len(LG)) # stationary foraging success
Om_t = np.zeros((len(LG),int(tf/T_REC_DEP))) # foraging success against time
Om_t_se = np.zeros((len(LG),int(tf/T_REC_DEP))) # its standard error
Rho_se = np.zeros((len(LG),len(Lz))) # standard error of the density

for ig in range(len(LG)): # loop over the depletion strengths
        print('g=',LG[ig]) # follow the progress
        [Lz,Rho[ig,:],Om[ig],Lt,Om_t[ig,:],Om_t_se[ig,:],Rho_se[ig,:]] = SimuDep(THETA_DEP,LG[ig],GAM,ELL,N_FORAGERS,tf,tavg,SEED) # simulation

np.save('./files/Lz_fig4.npy',Lz)
np.save('./files/Lt_fig4.npy',Lt)
np.save('./files/Rho_fig4.npy',Rho)
np.save('./files/Om_fig4.npy',Om)
np.save('./files/Om_t_fig4.npy',Om_t)
np.save('./files/Om_t_se_fig4.npy',Om_t_se)
np.save('./files/Rho_se_fig4.npy',Rho_se)
