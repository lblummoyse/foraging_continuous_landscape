# Simulations of the full model: the decision variable x is integrated in time (Euler-Maruyama) and the position Y=k*h jumps when x leaves the window
# All the functions simulate many independent foragers in parallel (vectors of length N)
import numpy as np
from params import *
from landscape import phi, dphi, phi2

def get_exit(x_old,x_new,theta,s2dt,rng): # window edge reached during the time step (with the Brownian bridge)
        up = x_new>=theta # the new value is beyond the upper edge
        down = x_new<=-theta # the new value is beyond the lower edge
        inside = ~(up|down) # walkers that are still inside the window
        if inside.any(): # a path that ends inside may have crossed an edge and come back
                pu = np.exp(-2.0*np.clip((theta-x_old)*(theta-x_new),0,None)/s2dt) # probability that the bridge touches the upper edge
                pd = np.exp(-2.0*np.clip((theta+x_old)*(theta+x_new),0,None)/s2dt) # probability that the bridge touches the lower edge
                u = rng.random(x_old.size) # random numbers for the upper edge
                v = rng.random(x_old.size) # random numbers for the lower edge
                bu = inside&(u<pu) # hidden crossing of the upper edge
                bd = inside&(v<pd)&~bu # hidden crossing of the lower edge (the upper one wins if both are drawn)
                up |= bu # add the hidden upper crossings
                down |= bd # add the hidden lower crossings
        return up,down # walkers that reached the upper edge, the lower edge

def get_start(ini,N,rng): # initial lattice sites of the foragers
        if ini==0: # stationary runs: half of the foragers start at the richest peak (Y=0) and half at the second peak (Y=1.5)
                return np.where(np.arange(N)%2==0,0,K0)
        return np.full(N,K0) # finite-time runs: everybody starts at the second peak

def Simu(theta,b,N,ini,tf,tburn,Ltm,seed,nblock=1): # 1D simulation of N foragers (nblock>1: also returns the standard error of the distribution, from blocks of foragers)
        # Outputs: Hist (fraction of time at each site after tburn), Wm (time average of the food of each forager after tburn),
        # Omt (mean and standard error of the food over the foragers at the times Ltm: foraging success at finite time)
        rng = np.random.default_rng(seed) # random number generator
        dt = get_dt(theta) # time step
        sig = np.sqrt(2*D*dt) # standard deviation of the noise during a time step
        x = np.zeros(N) # decision variable of each forager
        k = get_start(ini,N,rng) # lattice site of each forager
        ns = int(round(tf/dt)) # number of time steps of the simulation
        nburn = int(round(tburn/dt)) # number of time steps of the burn-in
        marks = {int(round(t/dt)):it for it,t in enumerate(Ltm)} # time steps at which the foraging success is recorded
        Hist = np.zeros(Kr-Kl+1) # time spent at each site after the burn-in
        ns_site = Kr-Kl+1 # number of sites
        blk = np.arange(N)%nblock # block of each forager (for the standard error of the distribution)
        Hblk = np.zeros(nblock*ns_site) # time spent at each site by each block
        Wm = np.zeros(N) # sum of the food at the position of each forager
        Omt = np.zeros((len(Ltm),2)) # mean and standard error of the food at the times Ltm
        nrec = 0 # number of measurements
        for it in range(1,ns+1): # loop over the time steps
                x_old = x # decision variable before the step
                x = x_old + dphi(x_old+k*h,b)*dt + sig*rng.standard_normal(N) # drift = food gradient at the sampled place Y+x, plus noise
                up,down = get_exit(x_old,x,theta,2*D*dt,rng) # walkers that reached an edge
                hit = up|down # walkers that make a step
                if hit.any(): # at least one forager decides
                        k = np.clip(k+up.astype(int)-down.astype(int),Kl,Kr) # step of +-h with reflecting ends
                        x = np.where(hit,0.0,x) # reset of the decision variable
                if it-1>=nburn and (it-1)%REC_EVERY==0: # measurement after the burn-in
                        Hist += np.bincount(k-Kl,minlength=Kr-Kl+1) # count the sites occupied
                        if nblock>1: Hblk += np.bincount(blk*ns_site+k-Kl,minlength=nblock*ns_site) # same, block by block
                        Wm += phi(k*h,b) # add the food at the positions
                        nrec += 1 # one more measurement
                if it in marks: # time at which the foraging success is recorded
                        f = phi(k*h,b) # food at the positions
                        Omt[marks[it],:] = [f.mean(),f.std()/np.sqrt(N)] # mean and standard error
        if nblock>1: # distribution of each block and its standard error over the blocks
                Hb = Hblk.reshape(nblock,ns_site)
                Hb = Hb/np.maximum(Hb.sum(axis=1,keepdims=True),1)
                return [Hist/max(Hist.sum(),1),Wm/max(nrec,1),Omt,Hb.std(axis=0,ddof=1)/np.sqrt(nblock)] # plus standard error of the distribution
        return [Hist/max(Hist.sum(),1),Wm/max(nrec,1),Omt] # distribution, time-averaged food, finite-time success

def SimuCycle(theta,Y,N,seed): # one decision at a fixed position Y (no step is made): checks the exact window quantities of theory.py
        rng = np.random.default_rng(seed) # random number generator
        dt = get_dt(theta,DT_MAX_CYC,DT_FRAC_CYC) # time step
        x = np.zeros(N) # decision variables
        T = np.zeros(N) # decision times
        side = np.zeros(N) # edge reached: +1 upper, -1 lower
        alive = np.ones(N,bool) # decisions that are not finished
        idx = np.arange(N) # indices of the decisions
        while alive.any(): # until all the decisions are finished
                xa = x[alive] # unfinished decision variables
                xn = xa + dphi(xa+Y)*dt + np.sqrt(2*D*dt)*rng.standard_normal(xa.size) # one time step
                up,down = get_exit(xa,xn,theta,2*D*dt,rng) # edge reached
                ia = idx[alive] # indices of the unfinished decisions
                T[ia] += dt # time spent
                x[ia] = xn # new decision variables
                side[ia[up]] = 1 # upper edge
                side[ia[down]] = -1 # lower edge
                T[ia[up|down]] -= 0.5*dt # on average the crossing is in the middle of the step
                alive[ia[up|down]] = False # these decisions are finished
        return [np.mean(side==1),np.mean(side==-1),T.mean(),np.sqrt(np.mean(side==1)*np.mean(side==-1)/N),T.std()/np.sqrt(N)] # probability of the upper edge, of the lower edge, mean decision time and the standard errors of the probability and of the time

def SimuDep(theta,g,gam,ell,N,tf,tavg,seed): # N foragers eat a shared food that recovers (depletion)
        # outputs: grid Lz, density of foragers Rho (mean over the last tavg), stationary food success Om, times Lt and food success Omt
        rng = np.random.default_rng(seed) # random number generator
        dt = get_dt(theta) # time step
        Lz = np.arange(Z_MIN,Z_MAX+DZ/2,DZ) # grid of the food field
        Nz = Lz.size # number of grid points
        food0 = phi(Lz) # food without foragers
        food = food0.copy() # current food
        kk = np.arange(-int(N_SIGMA_KERNEL*ell/DZ),int(N_SIGMA_KERNEL*ell/DZ)+1)*DZ # positions of the depletion kernel
        G = np.exp(-kk**2/(2*ell**2)) # Gaussian of width ell
        G /= G.sum()*DZ # normalisation of the kernel to 1
        c = g*gam # consumption rate
        x = np.zeros(N) # decision variables
        k = np.where(np.arange(N)%2==0,0,K0) # half of the foragers start at the richest peak (Y=0) and half at the second peak (Y=1.5)
        nbin = int(tf/T_REC_DEP) # number of time bins of the foraging success
        blk = np.arange(N)%N_BLOCK # block of each forager (for the standard errors)
        Fbin = np.zeros((N,nbin)) # food at the position of each forager, summed in each time bin
        Rb = np.zeros(N_BLOCK*Nz) # sum of the densities of each block of foragers
        Omt = np.zeros(nbin) # sum of the foraging success in each bin
        cnt = np.zeros(nbin) # number of measurements in each bin
        Rho = np.zeros(Nz) # sum of the densities of foragers
        nacc = 0 # number of measurements for the stationary state
        Om = 0.0 # sum of the stationary foraging success
        ns = int(tf/dt) # number of time steps
        nfirst = int((tf-tavg)/dt) # first time step of the stationary average
        for it in range(ns): # loop over the time steps
                slope = np.gradient(food,DZ) # gradient of the current food field
                Y = np.clip(x+k*h,Lz[0]+DZ,Lz[-1]-DZ) # sampled places, inside the grid
                x_old = x # decision variable before the step
                x = x_old + np.interp(Y,Lz,slope)*dt + np.sqrt(2*D*dt)*rng.standard_normal(N) # drift = gradient of the food at the sampled place
                up,down = get_exit(x_old,x,theta,2*D*dt,rng) # walkers that reached an edge
                hit = up|down # foragers that make a step
                if hit.any(): # at least one forager decides
                        k = np.clip(k+up.astype(int)-down.astype(int),Kl,Kr) # step of +-h with reflecting ends
                        x = np.where(hit,0.0,x) # reset of the decision variable
                site = np.clip(np.round((k*h-Lz[0])/DZ).astype(int),0,Nz-1) # grid point of each forager
                rho = np.bincount(site,minlength=Nz)/(N*DZ) # density of foragers
                food += dt*(-gam*(food-food0) - c*food*np.convolve(rho,G,mode='same')*DZ) # recovery toward phi and consumption
                ib = min(int(it*dt/T_REC_DEP),nbin-1) # time bin
                Omt[ib] += np.sum(rho*food)*DZ # food eaten by the group
                Fbin[:,ib] += food[site] # food at the position of each forager
                cnt[ib] += 1 # one more measurement in this bin
                if it>=nfirst and it%REC_EVERY==0: # stationary measurement
                        Rho += rho # add the density
                        Rb += np.bincount(blk*Nz+site,minlength=N_BLOCK*Nz) # same, block by block
                        nacc += 1 # one more measurement
                        Om += np.sum(rho*food)*DZ # add the food eaten
        Lt = (np.arange(nbin)+0.5)*T_REC_DEP # centre of the time bins
        Fm = Fbin/np.maximum(cnt,1) # mean food at the position of each forager in each bin
        Omt_se = Fm.std(axis=0)/np.sqrt(N) # standard error of the foraging success over the foragers
        Rbm = Rb.reshape(N_BLOCK,Nz)/np.maximum(Rb.reshape(N_BLOCK,Nz).sum(axis=1,keepdims=True),1)/DZ # density of each block
        Rho_se = Rbm.std(axis=0,ddof=1)/np.sqrt(N_BLOCK) # standard error of the density over the blocks
        return [Lz,Rho/nacc,Om/nacc,Lt,Omt/np.maximum(cnt,1),Omt_se,Rho_se] # grid, density, stationary success, times, success against time, standard errors

def get_exit_2D(x_old,x_new,theta,s2dt,rng): # window edge in 2D (a disk): hit and exit direction
        r_old = np.hypot(x_old[:,0],x_old[:,1]) # distance to the centre before the step
        r_new = np.hypot(x_new[:,0],x_new[:,1]) # distance to the centre after the step
        outside = r_new>=theta # the new value is outside the disk
        p = np.exp(-2.0*np.clip((theta-r_old)*(theta-r_new),0,None)/s2dt) # probability that the bridge on the radius touches the circle
        bridge = (~outside)&(rng.random(r_old.size)<p) # hidden crossing
        hit = outside|bridge # foragers that make a step
        n = np.zeros_like(x_old) # exit direction
        if hit.any(): # at least one forager decides
                d = x_new - x_old # chord of the step
                a = (d*d).sum(1) # quadratic equation of the intersection with the circle
                b = (x_old*d).sum(1) # same
                c = r_old**2 - theta**2 # same
                disc = np.sqrt(np.clip(b*b-a*c,0,None)) # square root of the discriminant
                s = np.clip(np.where(outside,(-b+disc)/np.maximum(a,1e-300),1.0),0,1) # fraction of the chord at the exit point
                e = np.where(bridge[:,None],x_new,x_old+s[:,None]*d) # exit point
                n = e/np.maximum(np.hypot(e[:,0],e[:,1]),1e-300)[:,None] # unit vector from the centre to the exit point
        return hit,n # which foragers decide, direction of their step

def Simu2D(theta,N,ini,tf,tburn,Ltm,seed): # 2D simulation of N foragers; Hist is the 2D histogram of the positions
        rng = np.random.default_rng(seed) # random number generator
        dt = get_dt(theta,DT_MAX_2D,DT_FRAC_2D,2) # time step
        x = np.zeros((N,2)) # decision variables (two components)
        if ini==0: # stationary runs: half of the foragers start at the richest peak (0,0) and half at the second peak on the diagonal
                Y = np.where((np.arange(N)%2==0)[:,None],0.0,LOCATION_2D)*np.ones((N,2)) # positions
        else: # finite-time runs: everybody starts at the second peak
                Y = np.full((N,2),LOCATION_2D) # same position
        edges = np.linspace(Zl,Zr,N_BINS_2D+1) # edges of the histogram bins
        Hist = np.zeros((N_BINS_2D,N_BINS_2D)) # time spent in each bin
        Wm = np.zeros(N) # sum of the food at the position of each forager
        nrec = 0 # number of measurements
        ns = int(round(tf/dt)) # number of time steps
        nburn = int(round(tburn/dt)) # number of time steps of the burn-in
        marks = {int(round(t/dt)):it for it,t in enumerate(Ltm)} # time steps at which the foraging success is recorded
        Omt = np.zeros((len(Ltm),2)) # mean and standard error of the food at the times Ltm
        for it in range(1,ns+1): # loop over the time steps
                g1 = 0.5*dphi(Y[:,0]+x[:,0]) # gradient of the 2D food along the first axis
                g2 = 0.5*dphi(Y[:,1]+x[:,1]) # gradient of the 2D food along the second axis
                xn = x + np.stack([g1,g2],1)*dt + np.sqrt(2*D*dt)*rng.standard_normal((N,2)) # one time step
                hit,n = get_exit_2D(x,xn,theta,2*D*dt,rng) # foragers that reached the edge and their direction
                x = xn # new decision variables
                if hit.any(): # at least one forager decides
                        Y[hit] += h*n[hit] # step of length h in the direction of the exit point
                        x[hit] = 0.0 # reset of the decision variable
                        Y = np.clip(Y,Zl,Zr) # reflecting ends
                if it-1>=nburn and (it-1)%REC_EVERY_2D==0: # measurement after the burn-in
                        Hist += np.histogram2d(Y[:,0],Y[:,1],bins=[edges,edges])[0] # count the positions
                        Wm += phi2(Y[:,0],Y[:,1]) # add the food at the positions
                        nrec += 1 # one more measurement
                if it in marks: # time at which the foraging success is recorded
                        f = phi2(Y[:,0],Y[:,1]) # food at the positions
                        Omt[marks[it],:] = [f.mean(),f.std()/np.sqrt(N)] # mean and standard error
        return [Hist/max(Hist.sum(),1),Wm/max(nrec,1),Omt] # distribution, time-averaged food, finite-time success
