import numpy as np
import pandas as pd
import os
import sys

# Ensure we can import from src if running as a script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model import DiseaseModel, pk_decay_exposure

def generate_patient_data(n_patients=850, t_span=np.linspace(0, 100, 20)):
    """
    Generates synthetic patient data for disease progression.
    """
    patient_data = []
    
    # Population parameters (mean and std dev)
    # Simulating inter-individual variability
    pop_params = {
        'k_prog_mean': 0.05, 'k_prog_std': 0.01,
        'D_max_mean': 100.0, 'D_max_std': 10.0,
        'E_max_mean': 0.6, 'E_max_std': 0.1,
        'EC50_mean': 2.0, 'EC50_std': 0.5
    }
    
    print(f"Generating data for {n_patients} patients...")
    
    for i in range(n_patients):
        # Sample individual parameters from log-normal or normal distributions
        # Using normal for simplicity, ensuring positivity
        k_prog = max(0.001, np.random.normal(pop_params['k_prog_mean'], pop_params['k_prog_std']))
        D_max = max(10.0, np.random.normal(pop_params['D_max_mean'], pop_params['D_max_std']))
        E_max = max(0.0, np.random.normal(pop_params['E_max_mean'], pop_params['E_max_std']))
        EC50 = max(0.01, np.random.normal(pop_params['EC50_mean'], pop_params['EC50_std']))
        
        params = {'k_prog': k_prog, 'D_max': D_max, 'E_max': E_max, 'EC50': EC50}
        
        # Initial condition (Disease burden at t=0)
        D0 = np.random.uniform(1.0, 5.0)
        
        # Simulate
        model = DiseaseModel(params)
        
        # Assume a standard dosing regimen (e.g., bolus at t=0)
        # C(t) = C0 * exp(-k_el * t)
        drug_func = lambda t: pk_decay_exposure(t, C0=5.0, k_el=0.05)
        
        solution = model.simulate([D0], t_span, drug_func)
        
        # Add measurement noise
        noise_std = 0.5
        observations = solution[:, 0] + np.random.normal(0, noise_std, size=len(t_span))
        observations = np.maximum(0, observations) # No negative disease burden
        
        # Store data
        for t, obs in zip(t_span, observations):
            patient_data.append({
                'PatientID': i,
                'Time': t,
                'Observation': obs,
                # In a real scenario, we wouldn't know these, but saving for reference/validation
                'True_k_prog': k_prog, 
                'True_E_max': E_max
            })
            
    df = pd.DataFrame(patient_data)
    return df

if __name__ == "__main__":
    # Output directory
    output_dir = os.path.join(os.path.dirname(__file__), '../data')
    os.makedirs(output_dir, exist_ok=True)
    
    df = generate_patient_data()
    output_path = os.path.join(output_dir, 'synthetic_patient_data.csv')
    df.to_csv(output_path, index=False)
    print(f"Data generated and saved to {output_path}")
