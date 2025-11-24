"""
run_simulation.py
Runs a single simulation trial for a given algorithm (LEACH, FixedLEACH, or NLEACH)
"""

import numpy as np
from tx_energy import tx_energy
from rx_energy import rx_energy

def run_simulation(nodes, PARAMS, algo_name):
    """
    Run a single simulation trial for the specified algorithm.
    
    Parameters:
    -----------
    nodes : dict
        Dictionary with 'x' and 'y' arrays containing node positions
    PARAMS : dict
        Dictionary containing all simulation parameters
    algo_name : str
        Algorithm name: 'LEACH', 'FixedLEACH', or 'NLEACH'
    
    Returns:
    --------
    metrics : dict
        Dictionary containing simulation metrics
    """
    
    # Initialize local copy of network state
    N = PARAMS['N']
    k = int(PARAMS['k'])
    EPOCH_LEN = PARAMS['EPOCH_LEN']
    
    local_nodes = {
        'x': nodes['x'].copy(),
        'y': nodes['y'].copy(),
        'energy': np.full(N, PARAMS['E_init'])
    }
    
    # Initialize eligibility counters
    if algo_name == 'LEACH':
        G = np.zeros(N)  # 0 = eligible
    elif algo_name == 'NLEACH':
        G = -1 * np.ones(N)  # < 0 = eligible
    else:
        G = None  # Not used for FixedLEACH
    
    # Data collectors for this single trial
    metrics = {
        'alive_nodes': np.zeros(PARAMS['MAX_ROUNDS']),
        'ch_count': np.zeros(PARAMS['MAX_ROUNDS']),
        'first_node_dead': PARAMS['MAX_ROUNDS'],
        'half_node_dead': PARAMS['MAX_ROUNDS']
    }
    
    # Log energy for epoch calculations
    energy_log = np.zeros((N, PARAMS['MAX_ROUNDS']))
    
    # MAIN ROUND LOOP
    for r in range(PARAMS['MAX_ROUNDS']):
        r_epoch = r % EPOCH_LEN
        
        # 1. Epoch Handling
        if r_epoch == 0:
            if algo_name == 'LEACH':
                # Reset eligibility for all alive nodes
                G[local_nodes['energy'] > 0] = 0
            elif algo_name == 'NLEACH':
                # Age eligibility: decrease G by 1 for ineligible nodes
                G[G >= 0] = G[G >= 0] - 1
        
        alive_mask = local_nodes['energy'] > 0
        current_alive_idx = np.where(alive_mask)[0]
        metrics['alive_nodes'][r] = len(current_alive_idx)
        
        if len(current_alive_idx) == 0:
            # All nodes are dead, stop simulation
            break
        
        # 2. Cluster Head Selection
        CHs = []
        
        if algo_name == 'FixedLEACH':
            # Select exactly 'k' nodes randomly from alive nodes
            num_alive = len(current_alive_idx)
            if num_alive <= k:
                CHs = current_alive_idx.tolist()
            else:
                # Random permutation to pick k distinct nodes
                CHs = np.random.choice(current_alive_idx, size=k, replace=False).tolist()
        
        else:
            # Probabilistic (LEACH or NLEACH)
            for i in current_alive_idx:
                eligible = False
                if algo_name == 'LEACH' and G[i] == 0:
                    eligible = True
                elif algo_name == 'NLEACH' and G[i] < 0:
                    eligible = True
                
                if eligible:
                    T_n_denom = 1 - PARAMS['p'] * r_epoch
                    if T_n_denom <= 0:
                        T_n = 1.0
                    else:
                        T_n = PARAMS['p'] / T_n_denom
                    
                    if np.random.rand() < T_n:
                        CHs.append(i)
                        if algo_name == 'LEACH':
                            G[i] = -1  # Mark as ineligible for this epoch
        
        # Fallback: Ensure at least one CH if any nodes are alive
        if len(CHs) == 0:
            rand_idx = np.random.choice(len(current_alive_idx))
            ch_node = current_alive_idx[rand_idx]
            CHs = [ch_node]
            
            if algo_name == 'LEACH' and G[ch_node] == 0:
                G[ch_node] = -1
        
        metrics['ch_count'][r] = len(CHs)
        
        # 3. Member Assignment
        member_of = np.zeros(N, dtype=int)
        for i in current_alive_idx:
            if i not in CHs:
                # Find nearest CH
                dists = np.sqrt((local_nodes['x'][i] - local_nodes['x'][CHs])**2 + 
                               (local_nodes['y'][i] - local_nodes['y'][CHs])**2)
                min_idx = np.argmin(dists)
                member_of[i] = CHs[min_idx]
        
        # 4. Energy Dissipation
        N_support = np.zeros(N, dtype=int)
        
        # a) Non-CH nodes transmit to their CH
        for i in current_alive_idx:
            if i not in CHs:
                ch_id = member_of[i]
                d = np.sqrt((local_nodes['x'][i] - local_nodes['x'][ch_id])**2 + 
                           (local_nodes['y'][i] - local_nodes['y'][ch_id])**2)
                E_tx = tx_energy(PARAMS['L'], d, PARAMS['E_elec'], 
                                PARAMS['E_fs'], PARAMS['E_mp'], PARAMS['d_0'])
                local_nodes['energy'][i] -= E_tx
        
        # b) CHs receive, aggregate, and transmit to BS
        for ch_id in CHs:
            members = np.where(member_of == ch_id)[0]
            N_support[ch_id] = len(members)
            
            # Rx & Aggregation energy
            E_rx_agg = (rx_energy(PARAMS['L'], PARAMS['E_elec']) + 
                       PARAMS['E_da'] * PARAMS['L']) * N_support[ch_id]
            
            # Tx to BS energy
            d_bs = np.sqrt((local_nodes['x'][ch_id] - PARAMS['BS'][0])**2 + 
                          (local_nodes['y'][ch_id] - PARAMS['BS'][1])**2)
            E_tx_bs = tx_energy(PARAMS['L'], d_bs, PARAMS['E_elec'], 
                               PARAMS['E_fs'], PARAMS['E_mp'], PARAMS['d_0'])
            
            local_nodes['energy'][ch_id] -= (E_rx_agg + E_tx_bs)
            
            # c) N-LEACH G-value update
            if algo_name == 'NLEACH':
                # G becomes proportional to N
                G[ch_id] = G[ch_id] + (k / N) * N_support[ch_id]
        
        # Clip energy at 0
        local_nodes['energy'] = np.maximum(local_nodes['energy'], 0)
        energy_log[:, r] = local_nodes['energy']
        
        # 5. Update Lifetime Metrics
        num_dead = N - np.sum(local_nodes['energy'] > 0)
        if num_dead >= (0.01 * N) and metrics['first_node_dead'] == PARAMS['MAX_ROUNDS']:
            metrics['first_node_dead'] = r
        if num_dead >= (0.50 * N) and metrics['half_node_dead'] == PARAMS['MAX_ROUNDS']:
            metrics['half_node_dead'] = r
    
    # Post-Trial Metric Calculation
    num_epochs = int(PARAMS['MAX_ROUNDS'] / EPOCH_LEN)
    metrics['std_dev_residual'] = np.zeros(num_epochs)
    epoch_energy_lost = np.zeros((N, num_epochs))
    energy_at_start_epoch = np.full(N, PARAMS['E_init'])
    
    for e in range(num_epochs):
        r_end = (e + 1) * EPOCH_LEN
        energy_at_end_epoch = energy_log[:, r_end - 1]
        
        # Std Dev of Residual Energy
        metrics['std_dev_residual'][e] = np.std(energy_at_end_epoch)
        
        # Mean Epoch Energy
        epoch_energy_lost[:, e] = energy_at_start_epoch - energy_at_end_epoch
        epoch_energy_lost[epoch_energy_lost < 0] = 0
        energy_at_start_epoch = energy_at_end_epoch
    
    # Average energy lost per epoch
    metrics['mean_epoch_energy'] = np.mean(epoch_energy_lost, axis=1)
    metrics['mean_epoch_energy'] = np.nan_to_num(metrics['mean_epoch_energy'])
    
    return metrics
