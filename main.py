"""
main.py
This script runs the simulation for LEACH, Fixed-LEACH, and N-LEACH
to reproduce the results from the N-LEACH paper.
"""

import numpy as np
import matplotlib.pyplot as plt
from run_simulation import run_simulation
from plot_paper_figures import plot_paper_figures

def main():
    print('Starting N-LEACH Paper Reproduction Simulation...')
    
    # 1. SIMULATION PARAMETERS (from paper)
    # Network Parameters
    PARAMS = {
        'N': 100,                    # Number of nodes
        'AREA': 100,                 # 100x100m area
        'BS': [50, 50],              # Base station at centroid
        'p': 0.05,                   # Desired CH percentage
        'k': None,                   # Desired number of CHs (calculated below)
        'EPOCH_LEN': None,           # Epoch length (calculated below)
        
        # Energy Parameters
        'E_init': 0.5,               # Initial energy (J)
        'L': 20000,                  # Packet size (bits)
        'E_elec': 50e-9,             # J/bit (Electronics)
        'E_da': 5e-9,                # J/bit (Data Aggregation)
        'E_fs': 10e-12,              # J/bit/m^2 (Free Space Amp)
        'E_mp': 0.0013e-12,          # J/bit/m^4 (Multipath Amp)
        'd_0': None,                 # Crossover distance (calculated below)
        
        # Simulation Control
        'MAX_ROUNDS': 400,           # Max rounds to simulate
        'TRIALS': 50                 # Number of topologies to average
    }
    
    # Calculate derived parameters
    PARAMS['k'] = PARAMS['p'] * PARAMS['N']
    PARAMS['EPOCH_LEN'] = int(1 / PARAMS['p'])  # 20 rounds
    PARAMS['d_0'] = np.sqrt(PARAMS['E_fs'] / PARAMS['E_mp'])
    
    # 2. DATA STRUCTURES FOR AGGREGATION
    algorithms = ['LEACH', 'FixedLEACH', 'NLEACH']
    num_algos = len(algorithms)
    num_epochs = int(PARAMS['MAX_ROUNDS'] / PARAMS['EPOCH_LEN'])
    
    # Pre-allocate storage
    RESULTS = {
        'alive_nodes': np.zeros((num_algos, PARAMS['MAX_ROUNDS'], PARAMS['TRIALS'])),
        'ch_count': np.zeros((num_algos, PARAMS['MAX_ROUNDS'], PARAMS['TRIALS'])),
        'first_dead': np.zeros((num_algos, PARAMS['TRIALS'])),
        'half_dead': np.zeros((num_algos, PARAMS['TRIALS'])),
        'mean_epoch_energy': np.zeros((num_algos, PARAMS['N'], PARAMS['TRIALS'])),
        'std_dev_residual': np.zeros((num_algos, num_epochs, PARAMS['TRIALS']))
    }
    
    # 3. RUN SIMULATION TRIALS
    for t in range(PARAMS['TRIALS']):
        if (t + 1) % 10 == 0 or t == 0:
            print(f"Running Trial {t+1}/{PARAMS['TRIALS']}...")
        
        # Set RNG seed for a reproducible, unique topology
        np.random.seed(t)
        
        # Create the initial network topology
        nodes = {
            'x': PARAMS['AREA'] * np.random.rand(PARAMS['N']),
            'y': PARAMS['AREA'] * np.random.rand(PARAMS['N'])
        }
        
        for a, algo_name in enumerate(algorithms):
            # Run one full simulation trial
            metrics = run_simulation(nodes, PARAMS, algo_name)
            
            # Store the metrics from this trial
            RESULTS['alive_nodes'][a, :, t] = metrics['alive_nodes']
            RESULTS['ch_count'][a, :, t] = metrics['ch_count']
            RESULTS['first_dead'][a, t] = metrics['first_node_dead']
            RESULTS['half_dead'][a, t] = metrics['half_node_dead']
            RESULTS['mean_epoch_energy'][a, :, t] = metrics['mean_epoch_energy']
            RESULTS['std_dev_residual'][a, :, t] = metrics['std_dev_residual']
    
    print('Simulation complete. Calculating averages...')
    
    # 4. CALCULATE AVERAGES
    AVG_RESULTS = {
        'alive_nodes': np.mean(RESULTS['alive_nodes'], axis=2),
        'first_dead': np.mean(RESULTS['first_dead'], axis=1),
        'half_dead': np.mean(RESULTS['half_dead'], axis=1),
        'mean_epoch_energy': np.mean(RESULTS['mean_epoch_energy'], axis=2),
        'std_dev_residual': np.mean(RESULTS['std_dev_residual'], axis=2)
    }
    
    # For CH count, we need the raw data for histograms
    ALL_CH_COUNTS = {
        'leach': RESULTS['ch_count'][0, :, :].flatten(),
        'fixed': RESULTS['ch_count'][1, :, :].flatten()
    }
    
    # For Squared Error, calculate from Averages
    theo_avg_energy = np.mean(AVG_RESULTS['mean_epoch_energy'], axis=1, keepdims=True)
    AVG_RESULTS['sq_error'] = (AVG_RESULTS['mean_epoch_energy'] - theo_avg_energy) ** 2
    
    # 5. DISPLAY LIFETIME RESULTS (Table II)
    print('\n--- Average Network Lifetime (Rounds) ---')
    print('Algorithm    | 1% Dead (Sim) | 1% Dead (Paper) | 50% Dead (Sim) | 50% Dead (Paper)')
    print('----------------------------------------------------------------------------------')
    print(f"LEACH        | {AVG_RESULTS['first_dead'][0]:13.2f} | {156.70:15.2f} | "
          f"{AVG_RESULTS['half_dead'][0]:14.2f} | {241.36:15.2f}")
    print(f"Fixed-LEACH  | {AVG_RESULTS['first_dead'][1]:13.2f} | {167.30:15.2f} | "
          f"{AVG_RESULTS['half_dead'][1]:14.2f} | {246.40:15.2f}")
    print(f"N-LEACH      | {AVG_RESULTS['first_dead'][2]:13.2f} | {175.84:15.2f} | "
          f"{AVG_RESULTS['half_dead'][2]:14.2f} | {243.02:15.2f}")
    
    gain_sim = (AVG_RESULTS['first_dead'][2] - AVG_RESULTS['first_dead'][0]) / AVG_RESULTS['first_dead'][0] * 100
    print(f"\nN-LEACH Gain vs LEACH (1% Dead): {gain_sim:.2f}% (Paper: 12.21%)")
    
    # Calculate percentage improvements over LEACH
    print('\n' + '='*100)
    print('--- PERCENTAGE IMPROVEMENT OVER LEACH (Baseline) ---')
    print('='*100)
    print(f"{'Metric':<40} | {'Fixed-LEACH':<25} | {'N-LEACH':<25}")
    print('-'*100)
    
    # 1% Dead improvement
    leach_1pct = AVG_RESULTS['first_dead'][0]
    fixed_1pct = AVG_RESULTS['first_dead'][1]
    nleach_1pct = AVG_RESULTS['first_dead'][2]
    
    fixed_gain_1pct = ((fixed_1pct - leach_1pct) / leach_1pct) * 100
    nleach_gain_1pct = ((nleach_1pct - leach_1pct) / leach_1pct) * 100
    
    print(f"{'First Node Dead (1% Dead)':<40} | {fixed_gain_1pct:>+10.2f}% {fixed_1pct:>10.2f}r | {nleach_gain_1pct:>+10.2f}% {nleach_1pct:>10.2f}r")
    
    # 50% Dead improvement
    leach_50pct = AVG_RESULTS['half_dead'][0]
    fixed_50pct = AVG_RESULTS['half_dead'][1]
    nleach_50pct = AVG_RESULTS['half_dead'][2]
    
    fixed_gain_50pct = ((fixed_50pct - leach_50pct) / leach_50pct) * 100
    nleach_gain_50pct = ((nleach_50pct - leach_50pct) / leach_50pct) * 100
    
    print(f"{'Half Nodes Dead (50% Dead)':<40} | {fixed_gain_50pct:>+10.2f}% {fixed_50pct:>10.2f}r | {nleach_gain_50pct:>+10.2f}% {nleach_50pct:>10.2f}r")
    
    # Energy variance (lower is better, so improvement = reduction)
    leach_energy_var = np.var(AVG_RESULTS['mean_epoch_energy'][0, :])
    fixed_energy_var = np.var(AVG_RESULTS['mean_epoch_energy'][1, :])
    nleach_energy_var = np.var(AVG_RESULTS['mean_epoch_energy'][2, :])
    
    fixed_energy_improvement = ((leach_energy_var - fixed_energy_var) / leach_energy_var) * 100
    nleach_energy_improvement = ((leach_energy_var - nleach_energy_var) / leach_energy_var) * 100
    
    print(f"{'Energy Variance Reduction':<40} | {fixed_energy_improvement:>+10.2f}%            | {nleach_energy_improvement:>+10.2f}%")
    
    # Average standard deviation of residual energy (lower is better)
    leach_avg_std = np.mean(AVG_RESULTS['std_dev_residual'][0, :])
    fixed_avg_std = np.mean(AVG_RESULTS['std_dev_residual'][1, :])
    nleach_avg_std = np.mean(AVG_RESULTS['std_dev_residual'][2, :])
    
    fixed_std_improvement = ((leach_avg_std - fixed_avg_std) / leach_avg_std) * 100
    nleach_std_improvement = ((leach_avg_std - nleach_avg_std) / leach_avg_std) * 100
    
    print(f"{'Residual Energy Std Dev Reduction':<40} | {fixed_std_improvement:>+10.2f}%            | {nleach_std_improvement:>+10.2f}%")
    
    # Average squared error (lower is better)
    leach_avg_sq_err = np.mean(AVG_RESULTS['sq_error'][0, :])
    fixed_avg_sq_err = np.mean(AVG_RESULTS['sq_error'][1, :])
    nleach_avg_sq_err = np.mean(AVG_RESULTS['sq_error'][2, :])
    
    fixed_sq_err_improvement = ((leach_avg_sq_err - fixed_avg_sq_err) / leach_avg_sq_err) * 100
    nleach_sq_err_improvement = ((leach_avg_sq_err - nleach_avg_sq_err) / leach_avg_sq_err) * 100
    
    print(f"{'Squared Error Reduction':<40} | {fixed_sq_err_improvement:>+10.2f}%            | {nleach_sq_err_improvement:>+10.2f}%")
    
    print('='*100)
    print('\nNote: Positive % = Improvement, Negative % = Degradation')
    print('      "r" = rounds')
    print('='*100)
    
    # 6. GENERATE PLOTS
    plot_paper_figures(AVG_RESULTS, ALL_CH_COUNTS, PARAMS)
    
    print('Done.')

if __name__ == '__main__':
    main()
