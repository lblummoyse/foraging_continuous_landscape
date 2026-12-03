# Food landscape (the parameters are in params.py)
import numpy as np
from params import PHI_BASE, PHI_AMP, PHI_FREQ, b0

def phi(z,b=b0): # food landscape: three peaks of decreasing height, b sets the depth of the valleys
        return PHI_BASE + PHI_AMP*np.cos(z) + b*np.cos(PHI_FREQ*z) # sum of two cosines

def dphi(z,b=b0): # gradient of the food, the drift of the decision variable
        return -PHI_AMP*np.sin(z) - PHI_FREQ*b*np.sin(PHI_FREQ*z) # derivative of phi

def phi2(z1,z2): # 2D landscape with nine peaks
        return 0.5*(phi(z1) + phi(z2)) # mean of the 1D landscapes along the two axes
