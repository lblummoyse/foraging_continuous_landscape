# Simulations of the channel experiment (Fig 6b,c): foragers released at a site, absorbed at the richest site (k=0) and, for the probability, at the second site (k=K0)
import sys
sys.path.insert(0, '../functions')
import numpy as np
from params import *
from landscape import phi, dphi
from simu import get_exit
from ckpt import cached

def SimuFP(theta,j,N,absorb_second,seed,b=b0): # first passage from site j: absorbed at k=0 (and at k=K0 if absorb_second); reflecting wall at KW
        rng = np.random.default_rng(seed)
        dt = get_dt(theta); sig = np.sqrt(2*D*dt)
        k = np.full(N,j); x = np.zeros(N); t_end = np.full(N,np.nan); out = np.full(N,-1) # -1: not absorbed yet, 0: richest site, 1: second site
        alive = np.ones(N,bool); t = 0.
        while alive.any() and t<T_MAX:
                t += dt
                xa = x[alive]; ka = k[alive]
                xn = xa + dphi(xa+ka*h,b)*dt + sig*rng.standard_normal(xa.size)
                up,down = get_exit(xa,xn,theta,2*D*dt,rng)
                hit = up|down
                kn = np.clip(ka+up.astype(int)-down.astype(int),0,KW)
                xn = np.where(hit,0.0,xn)
                idx = np.where(alive)[0]
                k[idx] = kn; x[idx] = xn
                done = (kn==0)|((kn==K0)&absorb_second)
                if done.any():
                        di = idx[done]
                        alive[di] = False; t_end[di] = t; out[di] = np.where(kn[done]==0,0,1)
        return [out,t_end]

def Run():
        P = np.zeros((len(LTH_P),len(LJ_P),2)) # probability of the richest site and standard error
        for a,th in enumerate(LTH_P):
                for c,j in enumerate(LJ_P):
                        out,_ = cached('exp_p_%d_%d'%(a,c),lambda: SimuFP(th,j,N_P,True,SEED_EXP+100*a+c))
                        p = np.mean(out==0); P[a,c] = [p,np.sqrt(p*(1-p)/N_P)]
        Tm = np.zeros((len(LTH_T),2)) # mean time and standard error
        for a,th in enumerate(LTH_T):
                out,te = cached('exp_t_%d'%a,lambda: SimuFP(th,K0,N_T,False,SEED_EXP+1000+a))
                Tm[a] = [np.nanmean(te),np.nanstd(te)/np.sqrt(np.sum(~np.isnan(te)))]
                print(th,Tm[a],'absorbed',np.mean(out==0),flush=True)
        np.save('./files/exp_P.npy',P); np.save('./files/exp_T.npy',Tm)
        print(np.round(P[...,0],3))

if __name__=='__main__': Run()
