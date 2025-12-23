# QSP Model Development for Disease Progression

## Project Overview
This project implements a Quantitative Systems Pharmacology (QSP) model to predict disease progression and drug response. It includes a simulation engine based on Ordinary Differential Equations (ODEs) and a parameter optimization pipeline to fit the model to patient data.

## Features
- **QSP Model**: ODE-based model representing disease growth and drug-induced inhibition.
- **Synthetic Data Generation**: Simulates clinical trial data for 850+ patients with inter-individual variability.
- **Parameter Optimization**: Uses `scipy.optimize` to estimate patient-specific parameters (e.g., disease progression rate, drug efficacy) from time-series data.
- **Analysis**: Evaluates the accuracy of parameter estimation.

## Project Structure
```
qsp_disease_progression/
├── data/                   # Generated data and results
├── src/
│   ├── __init__.py
│   ├── model.py            # ODE model definition
│   ├── data_generation.py  # Synthetic data generator
│   └── optimization.py     # Parameter estimation logic
├── notebooks/              # Jupyter notebooks for exploration
├── run_analysis.py         # Main script to run the pipeline
├── requirements.txt        # Python dependencies
└── README.md
```

## Model Description
The disease progression is modeled as:
$$ \frac{dD}{dt} = k_{prog} \cdot D \cdot (1 - \frac{D}{D_{max}}) - \frac{E_{max} \cdot C(t)}{EC_{50} + C(t)} \cdot D $$

Where:
- $D$: Disease burden
- $k_{prog}$: Progression rate
- $E_{max}$: Maximum drug effect
- $C(t)$: Drug concentration over time (PK model)

## Getting Started

### Prerequisites
- Python 3.8+
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### Running the Project
To generate data and run the optimization pipeline:
```bash
python run_analysis.py
```

This will:
1. Generate synthetic data for a cohort of patients.
2. Fit the QSP model to each patient's data.
3. Save results and generate a performance plot in the `data/` directory.

## Technologies
- **Python**: Core logic
- **NumPy & SciPy**: Numerical integration (ODEs) and optimization
- **Pandas**: Data handling
- **Matplotlib**: Visualization
