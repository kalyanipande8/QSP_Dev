import numpy as np
from scipy.integrate import odeint

class DiseaseModel:
    """
    Quantitative Systems Pharmacology (QSP) model for disease progression.
    
    Model Description:
    The model represents disease progression (e.g., tumor growth, biomarker level) 
    using a logistic growth term and a drug-induced inhibition term.
    
    Equation:
    dD/dt = k_prog * D * (1 - D / D_max) - (E_max * C(t) / (EC50 + C(t))) * D
    
    Where:
    - D: Disease burden (state variable)
    - k_prog: Intrinsic disease progression rate
    - D_max: Maximum disease burden (carrying capacity)
    - E_max: Maximum drug effect
    - EC50: Drug concentration for half-maximal effect
    - C(t): Drug concentration at time t
    """
    
    def __init__(self, params):
        """
        Initialize the model with parameters.
        
        Args:
            params (dict): Dictionary of model parameters.
                           Keys: 'k_prog', 'D_max', 'E_max', 'EC50'
        """
        self.params = params

    def ode_system(self, y, t, drug_conc_func):
        """
        Define the system of ODEs.
        """
        D = y[0]
        
        # Extract parameters
        k_prog = self.params.get('k_prog', 0.1)
        D_max = self.params.get('D_max', 100.0)
        E_max = self.params.get('E_max', 0.5)
        EC50 = self.params.get('EC50', 1.0)
        
        # Get drug concentration at current time
        C = drug_conc_func(t)
        
        # Calculate Drug Effect (Emax model)
        Effect = (E_max * C) / (EC50 + C)
        
        # Differential equation
        # Growth - Killing
        dDdt = k_prog * D * (1 - D / D_max) - Effect * D
        
        return [dDdt]

    def simulate(self, y0, t_span, drug_conc_func):
        """
        Simulate the model over a time span.
        
        Args:
            y0 (list): Initial conditions [D0]
            t_span (array): Time points for simulation
            drug_conc_func (callable): Function that returns drug concentration C given time t
            
        Returns:
            array: Simulated state variables over time
        """
        return odeint(self.ode_system, y0, t_span, args=(drug_conc_func,))

def constant_exposure(t, concentration=0.0):
    """Helper for constant drug exposure"""
    return concentration

def pk_decay_exposure(t, C0=10.0, k_el=0.1):
    """Helper for simple PK decay: C(t) = C0 * exp(-k_el * t)"""
    return C0 * np.exp(-k_el * t)
