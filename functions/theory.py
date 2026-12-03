# Theory. Exact in 1D: the decision at a position Y is a drift-diffusion in a window, solved by quadrature (get_window);
# the positions form a Markov chain on Y=k*h, whose stationary law follows from detailed balance (get_distribution).
import numpy as np
from scipy.linalg import solve_banded, expm
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.integrate import cumulative_trapezoid, trapezoid
from params import *
from landscape import phi, dphi, phi2

def get_window(phi_fun,Y,theta): # exact quadrature for one decision at position(s) Y
        Y = np.atleast_1d(np.asarray(Y,float)) # positions as a vector
        u = np.linspace(-theta,theta,NU) # grid of the decision variable in the window
        mid = NU//2 # index of x=0
        f = phi_fun(Y[:,None]+u[None,:]) # food at the sampled places
        f = f - f[:,[mid]] # food relative to the starting place
        s = np.exp(-f/D) # scale density
        m = np.exp(f/D)/D # speed density
        Sp = cumulative_trapezoid(s,u,axis=1,initial=0.0) # integral of s from -theta to x
        Sm = cumulative_trapezoid(s[:,::-1],-u[::-1],axis=1,initial=0.0)[:,::-1] # integral of s from x to theta
        norm = Sp[:,-1] # integral of s over the whole window
        I1 = trapezoid((Sp*m)[:,:mid+1],u[:mid+1],axis=1) # integral of the Green function on the left of x=0
        I2 = trapezoid((Sm*m)[:,mid:],u[mid:],axis=1) # integral of the Green function on the right of x=0
        T = (Sm[:,mid]*I1 + Sp[:,mid]*I2)/norm # mean decision time
        return [Sp[:,mid]/norm,Sm[:,mid]/norm,T] # probability of the upper edge, of the lower edge, mean decision time

def get_distribution(Pip,Pim,T): # distribution of the chain Y -> Y+-h (P) and fraction of time spent at each site (rho)
        lnP = np.concatenate([[0.0],np.cumsum(np.log(Pip[:-1])-np.log(Pim[1:]))]) # detailed balance P(k+1)/P(k) = pi_+(k)/pi_-(k+1), in logarithm
        P = np.exp(lnP-lnP.max()) # distribution of visits, without overflow
        P /= P.sum() # normalisation
        rho = P*T # time spent = number of visits times the mean decision time
        rho /= rho.sum() # normalisation
        return [P,rho] # visits, time

def get_chain(theta,b=b0,boltz=False): # exact chain on the lattice (or its small-step approximation, the Boltzmann law, if boltz=True)
        Y = np.arange(Kl,Kr+1)*h # lattice positions
        if boltz: # diffusion description: Boltzmann law with selectivity beta
                P = np.exp(theta/(D*h)*(phi(Y,b)-PHI_MAX)) # Boltzmann weights, without overflow
                P /= P.sum() # normalisation
                return [Y,P,P] # positions, visits and time are the same law
        [Pip,Pim,T] = get_window(lambda z: phi(z,b),Y,theta) # decision at each site
        [P,rho] = get_distribution(Pip,Pim,T) # stationary laws
        return [Y,P,rho] # positions, visits, time

def get_Omega(theta,b=b0): # stationary foraging success
        [Y,P,rho] = get_chain(theta,b) # stationary law
        return float(np.sum(rho*phi(Y,b))) # food averaged over the time spent

def get_diffusivity_(theta): # D_Y (same as get_diffusivity of params.py)
        return D*h**2/theta**2 # diffusion of the position

def get_Omega_2D(theta): # stationary foraging success in 2D (Boltzmann law, approximate)
        z = np.linspace(Zl,Zr,N_GRID_2D) # grid along each axis
        Z1,Z2 = np.meshgrid(z,z) # 2D grid
        p = phi2(Z1,Z2) # food on the grid
        w = np.exp(theta/(D*h)*(p-p.max())) # Boltzmann law with selectivity beta
        return float(np.sum(w*p)/np.sum(w)) # food averaged over the law

def get_Omega_t_fp(theta,Ltm,delta=h/10): # foraging success at the times Ltm from the diffusion description (12) solved on a grid of step delta (start at the second peak)
        Y = np.arange(round(Kl*h/delta),round(Kr*h/delta)+1)*delta # fine grid
        DY = get_diffusivity_(theta) # uniform diffusivity
        P = np.exp(theta/(D*h)*(phi(Y)-PHI_MAX)) # Boltzmann law
        n = Y.size # number of grid points
        wu = DY/delta**2*np.sqrt(P[1:]/P[:-1]) # rate to the right
        wd = DY/delta**2*np.sqrt(P[:-1]/P[1:]) # rate to the left
        L = np.zeros((n,n)); i = np.arange(n-1) # generator of the master equation on the grid
        L[i+1,i] += wu; L[i,i+1] += wd; L[i,i] -= wu; L[i+1,i+1] -= wd # gain and loss of each point
        sq = np.sqrt(P) # symmetrisation factor
        H = -(L*sq[None,:]/sq[:,None]); H = (H+H.T)/2 # symmetric matrix similar to the generator
        w,V = np.linalg.eigh(H) # eigenvalues and eigenvectors
        e0 = np.zeros(n); e0[np.argmin(abs(Y-K0*h))] = 1.0 # start at the second peak
        a0 = V.T@(e0/sq) # initial condition in the eigenbasis
        Om = [] # foraging success at each time
        for t in Ltm: # loop over the times
                p = sq*(V@(np.exp(-w*t)*a0)) # distribution at time t
                Om.append(float(np.sum(p*phi(Y))/np.sum(p))) # food averaged over the distribution
        return np.array(Om) # foraging success at the times Ltm

def get_Omega_t_fp_2D(theta,Ltm,delta=h/2): # foraging success at the times Ltm from the diffusion description (12) in 2D, solved on a grid of step delta (start at the second peak on the diagonal)
        Y = np.arange(round(Kl*h/delta),round(Kr*h/delta)+1)*delta # grid along each axis
        n = Y.size # points per axis
        k = get_diffusivity_(theta)/delta**2 # jump rate prefactor
        f = phi2(Y[:,None],Y[None,:]) # food on the grid
        sq = np.sqrt(np.exp(theta/(D*h)*(f-PHI_MAX))).ravel() # square root of the Boltzmann law (symmetrisation factor)
        f = f.ravel() # food at each grid point
        idx = np.arange(n*n).reshape(n,n) # index of each grid point
        rows = []; cols = []; diag = np.zeros(n*n) # sparse matrix entries
        for (a,b) in ((idx[:-1,:].ravel(),idx[1:,:].ravel()),(idx[:,:-1].ravel(),idx[:,1:].ravel())): # neighbours along each axis
                rows += [a,b]; cols += [b,a] # symmetric off-diagonal terms
                diag[a] -= k*sq[b]/sq[a] # loss from a to b with detailed balance
                diag[b] -= k*sq[a]/sq[b] # loss from b to a with detailed balance
        A = sp.csr_matrix((np.full(np.concatenate(rows).size,k),(np.concatenate(rows),np.concatenate(cols))),shape=(n*n,n*n))+sp.diags(diag) # symmetrised generator
        p0 = np.zeros(n*n); i0 = np.argmin(abs(Y-K0*h)); p0[idx[i0,i0]] = 1.0 # all at the second peak
        out = expm_multiply(A,p0/sq,start=Ltm[0],stop=Ltm[-1],num=len(Ltm),endpoint=True) # solution at the times Ltm
        return np.array([float(np.sum(sq*u*f)/np.sum(sq*u)) for u in out]) # food averaged over the distribution

def get_Omega_t_dep_fp(theta,g,gam,ell,tf,delta=h/5,b=b0): # foraging success against time with depletion from the diffusion description (12) in the current food (mean field); start: half at Y=0, half at the second peak; binned like the simulation
        Y = np.arange(round(Kl*h/delta),round(Kr*h/delta)+1)*delta # fine grid
        n = Y.size # number of grid points
        DY = get_diffusivity_(theta); beta = theta/(D*h) # diffusivity and selectivity
        Lz = np.arange(Z_MIN,Z_MAX+DZ/2,DZ) # grid of the food field
        food0 = phi(Lz,b) # food without foragers
        food = food0.copy() # current food
        c = g*gam # consumption rate
        G = np.exp(-(Lz[:,None]-Y[None,:])**2/(2*ell**2))/(np.sqrt(2*np.pi)*ell) # depletion kernel
        p = np.zeros(n); p[np.argmin(abs(Y-0.0))] = 0.5; p[np.argmin(abs(Y-K0*h))] += 0.5 # initial distribution
        nstep = int(round(tf/DT_THEORY_DEP)) # number of time steps
        Om = np.zeros(nstep) # foraging success at each step
        i = np.arange(n-1) # indices of the neighbouring points
        for it in range(nstep): # loop over the time steps
                fY = np.interp(Y,Lz,food) # food on the grid
                wu = DY/delta**2*np.exp(beta*(fY[1:]-fY[:-1])/2) # rate to the right
                wd = DY/delta**2*np.exp(beta*(fY[:-1]-fY[1:])/2) # rate to the left
                L = np.zeros((n,n)) # generator
                L[i+1,i] += wu; L[i,i+1] += wd; L[i,i] -= wu; L[i+1,i+1] -= wd # gain and loss
                p = expm(L*DT_THEORY_DEP)@p; p /= p.sum() # position after one step
                a = gam + c*(G@p) # recovery plus consumption rate
                food = gam*food0/a + (food-gam*food0/a)*np.exp(-a*DT_THEORY_DEP) # exact update of the food over one step
                Om[it] = np.sum(p*np.interp(Y,Lz,food)) # food at the position of the foragers
        tt = (np.arange(nstep)+1)*DT_THEORY_DEP # time of each step
        nbin = int(tf/T_REC_DEP) # number of bins
        Omb = np.array([Om[(tt>T_REC_DEP*i_)&(tt<=T_REC_DEP*(i_+1))].mean() for i_ in range(nbin)]) # bin averages
        return [(np.arange(nbin)+0.5)*T_REC_DEP,Omb] # bin centres, foraging success

def get_chain_dep_fp(theta,g,ell,delta=h/5): # stationary density with depletion from the diffusion description (12): Boltzmann law in the food phi0/(1+g G*P), solved self-consistently on a fine grid
        Y = np.arange(round(Kl*h/delta),round(Kr*h/delta)+1)*delta # fine grid
        beta = theta/(D*h) # selectivity
        K = np.exp(-(Y[:,None]-Y[None,:])**2/(2*ell**2))/(np.sqrt(2*np.pi)*ell) # depletion kernel
        P = np.ones(Y.size)/(Y.size*delta) # start from a uniform density
        for it in range(N_ITER): # fixed-point iteration
                food = phi(Y)/(1+g*(K@(P*delta))) # food seen by the animals
                new = np.exp(beta*(food-food.max())); new /= new.sum()*delta # Boltzmann law in this food
                change = np.abs(new-P).sum()*delta # distance to the previous density
                P = (1-DAMP)*P + DAMP*new # damped update
                if change<TOL: break # converged
        return [Y,P] # positions, density

# Channel experiment (Fig 6b,c): first passage in the diffusion description (small h and theta): scale density s_Y=exp(-beta phi), speed density m_Y=exp(beta phi)/D_Y
Y_RICH, Y_SEC, Y_END = 0.0, K0*h, KW*h # richest site, second site, reflecting wall
NG = 6001 # points of the integration grid
def get_prob_diff(theta,Y0,b=b0): # probability to reach the richest site before the second site, from Y0 (array)
        beta = theta/(D*h); Yg = np.linspace(Y_RICH,Y_SEC,NG)
        s = np.exp(-beta*(phi(Yg,b)-phi(Yg,b).max())) # scale density
        S = np.concatenate([[0],np.cumsum((s[1:]+s[:-1])/2*np.diff(Yg))]) # integral from the richest site
        return 1-np.interp(Y0,Yg,S)/S[-1] # integral from Y0 to the second site over the total
def get_time_diff(theta,Y0=Y_SEC,b=b0): # mean time to reach the richest site from Y0, reflecting wall at Y_END
        beta = theta/(D*h); DY = D*h**2/theta**2; Yg = np.linspace(Y_RICH,Y_END,NG); dY = np.diff(Yg)
        m = np.exp(beta*(phi(Yg,b)-phi(Yg,b).max()))/DY; s = 1/np.exp(beta*(phi(Yg,b)-phi(Yg,b).max())) # scaled by the same constant: product s*m is unchanged
        Mtail = np.concatenate([np.cumsum(((m[1:]+m[:-1])/2*dY)[::-1])[::-1],[0]]) # integral of m from z to the end
        integrand = s*Mtail
        I = np.concatenate([[0],np.cumsum((integrand[1:]+integrand[:-1])/2*dY)]) # integral from the richest site to z
        return np.interp(Y0,Yg,I)
