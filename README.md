# Foraging with a drift-diffusion decision in a landscape with several food maxima

Code of the figures of the paper "Mechanistic Theory of Foraging on a Continuous Food Landscape" (Lisa Blum Moyse, Albin Salazar, Zachary Kilpatrick, Ahmed El Hady).

A decision variable x accumulates the local food gradient, with noise, inside a window of half-width theta. When x reaches an edge, the animal steps by h in that direction and x is reset.

## Folders

* functions: functions of the model (all the parameters are in params.py, no number is written in the other scripts)
* paper_figures: scripts of the simulations and of the figures
* paper_figures/files: simulation results (.npy)
* paper_figures/figures: figures (.pdf)

## Files in functions

* params.py: all the parameters of the model, of the simulations (number of foragers, duration, burn-in, time steps, seeds) and of the theory
* landscape.py: the food landscape and its gradient
* simu.py: simulation of the full model: 1D (Simu), a single decision at a fixed position (SimuCycle), 1D with depletion by a group (SimuDep), 2D (Simu2D)
* theory.py: the theory: exact window quantities, exact stationary distribution of the chain, finite-time foraging success, depletion (stationary, and its time course), and the approximate 2D theory
* plot.py: fonts, colours, markers and sizes of the figures
* ckpt.py: checkpoints, so that an interrupted simulation can be restarted

## Files in paper_figures

Simulations of the figures (serial loops, long; results saved in files):

* SimuFig2.py, SimuFig3.py, SimuFig4.py, SimuFig5.py, SimuFig6.py: Figs 2 to 5 and the channel experiment (Fig 6b,c)

Figures (theory computed on the fly, simulations loaded from files; saved in figures):

* Fig1.py to Fig5.py: Figs 1 to 5
* SFig1.py: foraging success against the mobility (supplementary figure)
* Fig6.py: Fig 6b (mean time to the richest site against the threshold) and Fig 6c (probability to reach the richest site first against the release position)
* parameter_recovery.py: Fig 6d,e,f, Bayesian recovery of the decision parameters (theta, D) from simulated tracks, and the held-out prediction of the mean time in the channel (Appendix, Bayesian inference of the decision parameters). Self-contained (numpy, scipy, matplotlib). Without argument it simulates, infers, saves recovery_results.npz and plots (about 2 minutes). With --plot it only plots from recovery_results.npz, with --labels def the panel letters d, e, f and with --out the output name. With --calibrate it computes the coverage of the 95% credible intervals over 20 replicate datasets per animal
* RerunFig2.py: longer stationary simulations for Fig 2c,d (thresholds 0.15 and 0.2); usage python RerunFig2.py <index of the threshold>

## Use

* To plot the figures: go to paper_figures, run the simulations (SimuFig2.py to SimuFig6.py), then a single script, for example `python Fig2.py`
* To regenerate the simulations: go to paper_figures and run `python SimuFig2.py` (and so on). The files are overwritten
* To build Fig 6: run Fig6.py (Fig 6b,c), and `python parameter_recovery.py --labels def --out figures/Fig6def` (Fig 6d,e,f). The three PDFs are placed one under the other in the paper (Fig6a.pdf, the sketch of the channel experiment, is not drawn by these paper_figures; Fig6bc.pdf, Fig6def.pdf)

## Settings

* Shared by all the simulations (params.py): number of foragers N_FORAGERS (stationary) and N_FINITE (finite time), duration of a stationary simulation get_duration (longer for larger thresholds, first third discarded), times LTM of the finite-time foraging success, number of single decisions N_CYCLE, seed SEED
* Stationary runs start with half of the foragers at Y=0 and half at Y=1.5 (2D: (0,0) and (1.5,1.5)). Finite-time simulations start from the second peak
* The SimuFig scripts save each result in paper_figures/files/ckpt as soon as it is computed, so an interrupted run can be restarted with the same command and skips what is done.
* Theory: Fig 2 uses the exact decision quantities. Figs 3, 4 and 5 solve the diffusion description (get_Omega_t_fp, get_chain_dep_fp, get_Omega_t_dep_fp, get_Omega_t_fp_2D in functions/theory.py). Fig 6b,c use the first passage of the diffusion description (get_prob_diff, get_time_diff)
* Fig 6d,e,f (parameter_recovery.py): lattice Y = -0.8, ..., 3.8 with step h = 0.1 and valley depth b = 0.7; nine animals with D = 0.25, 0.5, 1 and beta = 1.5, 2.5, 3 (theta = beta D h); arena tracks of 20 foragers with 500 decisions each, channel of 400 foragers released at Y = 1.5, absorbed at Y = 0 and reflected at Y = 3; time step tau_free/320; 400 posterior samples. The random seeds are fixed

Requirements: numpy, scipy, matplotlib.
