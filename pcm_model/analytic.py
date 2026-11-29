#Neumann solution is exact analytical solution for 1D  stefan problem. Used to compare with our 2D numerical solution.
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf


def neumann_time(length, stefan_number, alpha):
    """Estimate the one-phase sharp-front time to cross the given length."""
    lam = brentq(
        lambda value: value * np.exp(value**2) * erf(value) - stefan_number / np.sqrt(np.pi),
        1e-6,
        5.0,
    )
    return length**2 / (4 * lam**2 * alpha)