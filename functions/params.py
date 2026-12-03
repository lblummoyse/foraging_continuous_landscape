# All the parameters of the model, of the simulations and of the theory. No number is written in the other scripts.
import numpy as np

# ---- Model
D = 0.5 # diffusion coefficient of the evidence (how noisy the perception is)
h = 0.1 # step of the forager (how far it moves after a decision)
b0 = 0.7 # valley-depth parameter of the default landscape
Zl = -0.85385 # left end of the domain: outer valley floor
Zr = 3.86684 # right end of the domain: outer valley floor
Kl = -8 # leftmost lattice site (position Y = k*h)
Kr = 38 # rightmost lattice site
K0 = 15 # lattice site of the second peak (Y = 1.5), where the finite-time runs start
LOCATION_2D = K0*h # coordinate of the second peak in 2D
PHI_BASE = 2.0 # mean level of the food landscape
PHI_AMP = 1.0 # amplitude of the main oscillation of the food landscape
PHI_FREQ = 4.0 # wavenumber of the second oscillation (valleys)
PHI_MAX = PHI_BASE + PHI_AMP + b0 # highest food value of the default landscape

# ---- Thresholds of the figures: evenly spaced beta, mu and D_Y
LBETA = [1,2,3,4,5,6] # selectivity beta = theta/(D*h)
LMU = [0.35,0.68,1.01,1.34,1.67,2.0] # mobility mu = h/theta
LDY = [0.1,0.46,0.82,1.18,1.54,1.9] # exploration diffusivity D_Y = D*h^2/theta^2
N_DECIMALS = 4 # rounding of the thresholds so that equal values are recognised
LTH_FIG2 = [0.1,0.15,0.2] # thresholds of Fig2 and of Fig3A
LB = [0.3,0.5,0.7,0.9,1.1] # valley-depth parameters of Fig2D
LK_MARK = list(range(-8,39,4)) # lattice sites of the markers (evenly spaced, same for all panels)
N_Y_CYCLE = 31 # number of positions of the single decisions of Fig3A
Y_MARGIN = 0.08 # distance between the first/last position of Fig3A and the ends of the domain

# ---- Settings shared by the simulations of all the figures
N_FORAGERS = 1000 # number of foragers of the stationary simulations
N_FINITE = 3000 # number of foragers of the finite-time simulations
N_CYCLE = 400000 # number of single decisions at a fixed position
N_BLOCK = 20 # number of blocks of foragers for the standard error of a distribution
LTM = [5.,20.] # times at which the finite-time foraging success is measured
TF_MIN = 300. # shortest duration of a stationary simulation
TAU_EQ = 37500. # duration per theta^2: equilibration is slower for larger thresholds
TF_MIN_2D = 60. # shortest duration of a stationary simulation in 2D (equilibration is faster than in 1D, and 2D is expensive)
TAU_EQ_2D = 7500. # duration per theta^2 in 2D
TBURN_FRAC = 1/3 # fraction of the simulation discarded before measuring (burn-in)
SEED = 0 # seed of the random numbers

# ---- Time steps
DT_MAX = 5e-3 # largest time step in 1D
DT_FRAC = 20 # number of time steps needed to cross the window in 1D
DT_MAX_CYC = 2e-3 # largest time step for single decisions
DT_FRAC_CYC = 30 # number of time steps needed to cross the window for single decisions
DT_MAX_2D = 4e-3 # largest time step in 2D
DT_FRAC_2D = 20 # number of time steps needed to cross the window in 2D
REC_EVERY = 5 # a measurement is made every REC_EVERY time steps in 1D
REC_EVERY_2D = 40 # same in 2D (positions are binned in 2D, so measurements are less frequent)
N_BINS_2D = 94 # number of bins per axis of the 2D histogram

# ---- Depletion by a group (Fig4)
THETA_DEP = 0.2 # threshold of Fig4
LG = [0.0,0.5,1.5] # depletion strengths
GAM = 0.2 # recovery rate of the food
ELL = 0.1 # range of the depletion
DZ = 0.02 # grid step of the food field
Z_MIN = -1.4 # left end of the food field
Z_MAX = 4.4 # right end of the food field
N_SIGMA_KERNEL = 5 # half-width of the depletion kernel, in units of ELL
T_REC_DEP = 5.0 # duration of the bins of the foraging success against time
T_PLOT_DEP = 150 # last time shown in Fig4B
DT_THEORY_DEP = 0.1 # time step of the theory of the foraging success against time with depletion
EVERY_PLOT = 3 # one marker out of EVERY_PLOT points in Fig4B

# ---- Theory
NU = 401 # points of the window quadrature
N_ITER = 3000 # maximal number of iterations of the self-consistent depletion
DAMP = 0.15 # damping of the self-consistent iteration
TOL = 1e-9 # convergence tolerance
N_GRID_2D = 400 # points per axis of the 2D Boltzmann average
LTH_THEORY = np.linspace(0.05,0.3,40) # thresholds of the 1D theory curves
LTH_THEORY_2D = np.linspace(0.05,0.3,21) # thresholds of the 2D theory curves

# ---- Functions of the threshold
def get_thresholds(): # the thresholds that correspond to the evenly spaced beta, mu and D_Y
        Lth_beta = [round(beta*D*h,N_DECIMALS) for beta in LBETA] # threshold = beta*D*h
        Lth_mu = [round(h/mu,N_DECIMALS) for mu in LMU] # threshold = h/mu
        Lth_DY = [round(float(np.sqrt(D*h**2/DY)),N_DECIMALS) for DY in LDY] # threshold = sqrt(D*h^2/D_Y)
        Lth = sorted(set(Lth_beta+Lth_mu+Lth_DY)) # all the different thresholds, to be simulated once
        return [Lth_beta,Lth_mu,Lth_DY,Lth] # lists used by the figures

def get_selectivity(theta): # beta
        return theta/(D*h) # threshold relative to the noise, per unit of step

def get_mobility(theta): # mu
        return h/theta # mean drift velocity per unit of gradient

def get_diffusivity(theta): # D_Y
        return D*h**2/theta**2 # diffusion of the position

def get_dt(theta,dtmax=DT_MAX,frac=DT_FRAC,dim=1): # time step of the simulations
        return min(dtmax,theta**2/(2*dim*D)/frac) # small compared with the time needed to cross the window

def get_duration(theta,dim=1): # duration and burn-in of a stationary simulation
        tf = max([TF_MIN,TF_MIN_2D][dim-1],[TAU_EQ,TAU_EQ_2D][dim-1]*theta**2) # longer for larger thresholds
        return [tf,tf*TBURN_FRAC] # the first third is discarded

# Channel experiment (Fig 6b,c)
KW = 30 # lattice site of the reflecting wall (Y = 3), as in the drawing of the set-up
LTH_P = [0.1,0.15,0.2] # thresholds of Fig 6c (probability)
LJ_P = [1,4,7,10,13] # release sites of Fig 6c (evenly spaced)
LTH_T = [0.05,0.08,0.11,0.14,0.17,0.2] # thresholds of Fig 6b (time, evenly spaced)
N_P = 3000 # foragers per release site (Fig 6c)
N_T = 4000 # foragers per threshold (Fig 6b)
T_MAX = 2000. # longest run (time units)
SEED_EXP = 1 # seed
