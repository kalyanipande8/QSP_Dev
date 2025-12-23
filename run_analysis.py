import os
import pandas as pd
import matplotlib.pyplot as plt
from src.data_generation import generate_patient_data
from src.optimization import run_population_fitting

def main():
    # 1. Generate Synthetic Data
    print("--- Step 1: Generating Synthetic Patient Data ---")
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    
    # Generate for a smaller subset for demonstration speed, or full 850
    # Using 50 for quick demo, user can change to 850
    n_patients = 50 
    print(f"Generating data for {n_patients} patients (demo mode). Modify n_patients in run_analysis.py for full scale.")
    
    df = generate_patient_data(n_patients=n_patients)
    data_path = os.path.join(data_dir, 'synthetic_patient_data.csv')
    df.to_csv(data_path, index=False)
    print(f"Data saved to {data_path}")
    
    # 2. Run Parameter Optimization
    print("\n--- Step 2: Running Parameter Optimization ---")
    results_df = run_population_fitting(df)
    results_path = os.path.join(data_dir, 'optimization_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"Optimization results saved to {results_path}")
    
    # 3. Analysis / Visualization
    print("\n--- Step 3: Analyzing Results ---")
    
    # Merge true values with estimates
    # We need to get true values from the original df (take first row per patient)
    true_params = df[['PatientID', 'True_k_prog', 'True_E_max']].drop_duplicates()
    analysis_df = pd.merge(results_df, true_params, on='PatientID')
    
    # Calculate correlations
    corr_k = analysis_df['est_k_prog'].corr(analysis_df['True_k_prog'])
    corr_E = analysis_df['est_E_max'].corr(analysis_df['True_E_max'])
    
    print(f"Correlation for k_prog: {corr_k:.4f}")
    print(f"Correlation for E_max: {corr_E:.4f}")
    
    # Plotting
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(analysis_df['True_k_prog'], analysis_df['est_k_prog'], alpha=0.7)
    plt.plot([0, 0.1], [0, 0.1], 'r--')
    plt.xlabel('True k_prog')
    plt.ylabel('Estimated k_prog')
    plt.title(f'k_prog Estimation (r={corr_k:.2f})')
    
    plt.subplot(1, 2, 2)
    plt.scatter(analysis_df['True_E_max'], analysis_df['est_E_max'], alpha=0.7)
    plt.plot([0, 1.0], [0, 1.0], 'r--')
    plt.xlabel('True E_max')
    plt.ylabel('Estimated E_max')
    plt.title(f'E_max Estimation (r={corr_E:.2f})')
    
    plot_path = os.path.join(data_dir, 'estimation_performance.png')
    plt.savefig(plot_path)
    print(f"Performance plot saved to {plot_path}")
    
    print("\n--- Project Execution Complete ---")

if __name__ == "__main__":
    main()
