# Longer stationary simulations for Fig2c,d (thresholds 0.15 and 0.2): the original runs were too short for the deepest valleys. Usage: python3 RerunFig2.py <index of threshold>
import sys; sys.path.insert(0,'../functions')
import numpy as np
from params import *
from simu import Simu
from ckpt import cached
FACTOR = 3 # duration relative to get_duration
ith = int(sys.argv[1]); theta = LTH_FIG2[ith]
[tf,tburn] = get_duration(theta)
for ib in range(len(LB)):
        cached('f2n_st_%d_%d'%(ith,ib),lambda: Simu(theta,LB[ib],N_FORAGERS,0,FACTOR*tf,FACTOR*tburn,[],SEED,N_BLOCK))
        print('done',ith,ib,flush=True)
