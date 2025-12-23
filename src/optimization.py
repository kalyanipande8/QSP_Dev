import numpy as np
from scipy.optimize import minimize
import pandas as pd
from src.model import DiseaseModel, pk_decay_exposure

def objective_function(params_array, t_data, y_data, fixed_params):
    """
    Objective function to minimize (Sum of Squared Errors).
    
    Args:
        params_array: List of parameters to estimate [k_prog, E_max, D0]
        t_data: Array of time points
        y_data: Array of observed values
        fixed_params: Dictionary of parameters that are held constant
        
    Returns:
        float: Sum of squared errors between model and data
    """
    k_prog, E_max, D0 = params_array
    
    # Constraints check (if not handled by bounds)
    if k_prog < 0 or E_max < 0 or D0 < 0:
        return 1e9
    
    # Construct full parameter dictionary
    params = fixed_params.copy()
    params['k_prog'] = k_prog
    params['E_max'] = E_max
    
    model = DiseaseModel(params)
    
    # Define drug exposure (Assumed known for this example)
    drug_func = lambda t: pk_decay_exposure(t, C0=5.0, k_el=0.05)
    
    # Simulate
    # We simulate at the exact time points of the data
    try:
        solution = model.simulate([D0], t_data, drug_func)
        predictions = solution[:, 0]
        
        # Calculate SSE
        sse = np.sum((y_data - predictions)**2)
        return sse
    except Exception as e:
        return 1e9 # Return high error if simulation fails

def fit_patient_parameters(patient_df):
    """
    Fit parameters for a single patient.
    
    Args:
        patient_df (pd.DataFrame): Data for a single patient containing 'Time' and 'Observation'
        
    Returns:
        dict: Estimated parameters and optimization status
    """
    t_data = patient_df['Time'].values
    y_data = patient_df['Observation'].values
    
    # Initial guesses [k_prog, E_max, D0]
    # D0 guess is the first observation
    initial_guess = [0.05, 0.5, y_data[0]] 
    
    # Fixed parameters (assuming population constants for identifiability)
    fixed_params = {
        'D_max': 100.0,
        'EC50': 2.0
    }
    
    # Bounds: (min, max)
    # k_prog: 0 to 1
    # E_max: 0 to 5
    # D0: 0 to 200
    bounds = ((0.0001, 1.0), (0.0, 5.0), (0.0, 200.0))
    
    result = minimize(
        objective_function, 
        initial_guess, 
        args=(t_data, y_data, fixed_params),
        bounds=bounds,
        method='L-BFGS-B'
    )
    
    return {
        'est_k_prog': result.x[0],
        'est_E_max': result.x[1],
        'est_D0': result.x[2],
        'success': result.success,
        'message': result.message,
        'final_sse': result.fun
    }

def run_population_fitting(df):
    """
    Run parameter estimation for all patients in the dataframe.
    """
    results = []
    patient_ids = df['PatientID'].unique()
    
    print(f"Starting parameter optimization for {len(patient_ids)} patients...")
    
    for pid in patient_ids:
        subset = df[df['PatientID'] == pid].sort_values('Time')
        fit_res = fit_patient_parameters(subset)
        fit_res['PatientID'] = pid
        results.append(fit_res)
        
        if pid % 50 == 0:
            print(f"Processed patient {pid}")
            
    return pd.DataFrame(results)
