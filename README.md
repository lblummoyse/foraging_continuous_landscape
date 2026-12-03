# Mechanistic Theory of Foraging on a Continuous Resource Landscape

Code of the figures of the paper "Mechanistic Theory of Foraging on a Continuous Resource Landscape" (Lisa Blum Moyse, Albin Salazar, Zachary Kilpatrick, Ahmed El Hady).
https://arxiv.org/abs/2612.04161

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
* parameter_recovery.py: Fig 6d,e,f, Bayesian recovery of the decision parameters (theta, D) from simulated tracks (about 2 minutes). Options: --plot (plot from recovery_results.npz), --labels, --out, --calibrate
* RerunFig2.py: longer stationary simulations for Fig 2c,d (thresholds 0.15 and 0.2); usage python RerunFig2.py <index of the threshold>

## Use

* To plot the figures: go to paper_figures, run the simulations (SimuFig2.py to SimuFig6.py), then a single script, for example `python Fig2.py`
* To regenerate the simulations: go to paper_figures and run `python SimuFig2.py` (and so on). The files are overwritten
* To build Fig 6: run Fig6.py (Fig 6b,c), and `python parameter_recovery.py --labels def --out figures/Fig6def` (Fig 6d,e,f).

Requirements: numpy, scipy, matplotlib.
