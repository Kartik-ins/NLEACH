import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns  # Use seaborn for enhanced aesthetics

def plot_paper_figures(AVG_RESULTS, ALL_CH_COUNTS, PARAMS):
    """
    Generate all plots for the N-LEACH paper reproduction with enhanced style
    and additional performance metrics (Throughput and Energy per Round).
    """

    print('Generating enhanced plots with Seaborn style...')

    # Apply seaborn style
    sns.set_style('whitegrid')

    # Define color palette
    scheme_colors = {
        'LEACH': '#E37D3D',
        'Fixed-LEACH': '#5A9BD5',
        'Proposed': '#70AD47'
    }
    scheme_labels = ['LEACH', 'Fixed-LEACH', 'Proposed (N-LEACH)']


    ## 📊 Figure 1: T(n) for 1 epoch
    plt.figure(figsize=(9, 5))
    p_fig1 = 0.1
    r_fig1 = np.arange(10)
    T_n = p_fig1 / (1 - p_fig1 * r_fig1)

    plt.bar(r_fig1, T_n, color=scheme_colors['LEACH'], alpha=0.8)
    
    plt.title('Probability Threshold T(n) per Round in an Epoch', 
              fontsize=14, fontweight='bold')

    # ✅ FIXED mathtext error: replaced \pmod with \mod
    plt.xlabel('Round in Epoch (r mod (1/p))', fontsize=12)

    plt.ylabel('Probability Threshold $T(n)$', fontsize=12)
    plt.xticks(r_fig1, [f'{x+1}' for x in r_fig1])
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    sns.despine(left=True)
    plt.tight_layout()


    ## 📈 Figures 2 & 4: Frequency of Cluster Heads
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Fig 2: LEACH
    sns.histplot(ALL_CH_COUNTS['leach'], bins=15, kde=True, ax=ax1,
                 color=scheme_colors['LEACH'], edgecolor='black', alpha=0.7)
    ax1.set_title('Figure 2: Distribution of CH Counts in LEACH', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Number of Cluster Heads', fontsize=12)
    ax1.set_ylabel('Frequency (Count)', fontsize=12)
    ax1.axvline(np.mean(ALL_CH_COUNTS['leach']), color='k', linestyle='--', linewidth=1.5)
    ax1.legend(['Mean CH Count'])
    ax1.grid(axis='y', linestyle='--', alpha=0.6)

    # Fig 4: Fixed-LEACH
    sns.histplot(ALL_CH_COUNTS['fixed'], bins=15, kde=True, ax=ax2,
                 color=scheme_colors['Fixed-LEACH'], edgecolor='black', alpha=0.7)
    ax2.set_title('Figure 4: Distribution of CH Counts in Fixed-LEACH', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Number of Cluster Heads', fontsize=12)
    ax2.set_ylabel('Frequency (Count)', fontsize=12)
    ax2.axvline(np.mean(ALL_CH_COUNTS['fixed']), color='k', linestyle='--', linewidth=1.5)
    ax2.legend(['Mean CH Count'])
    ax2.grid(axis='y', linestyle='--', alpha=0.6)

    plt.tight_layout(pad=3.0)


    ## 🔋 Figure 8: Alive nodes vs time
    plt.figure(figsize=(10, 6))
    rounds = np.arange(1, PARAMS['MAX_ROUNDS'] + 1)

    plt.plot(rounds, AVG_RESULTS['alive_nodes'][0, :], color=scheme_colors['LEACH'],
             linestyle='-', linewidth=2, label=scheme_labels[0])
    plt.plot(rounds, AVG_RESULTS['alive_nodes'][1, :], color=scheme_colors['Fixed-LEACH'],
             linestyle='--', linewidth=2, label=scheme_labels[1])
    plt.plot(rounds, AVG_RESULTS['alive_nodes'][2, :], color=scheme_colors['Proposed'],
             linestyle='-', marker='o', markevery=int(PARAMS['MAX_ROUNDS']/20),
             markersize=4, linewidth=2, label=scheme_labels[2])

    plt.title('Figure : Network Lifetime (Number of Alive Nodes vs. Time)', fontsize=14, fontweight='bold')
    plt.xlabel('Time (in Number of Rounds)', fontsize=12)
    plt.ylabel('Number of Alive Nodes', fontsize=12)
    plt.legend(loc='upper right', frameon=True, shadow=True)
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()


    ## 💰 Figures 9 & 10: Energy loss & squared error
    node_ids = np.arange(1, PARAMS['N'] + 1)
    theo_avg_line = np.mean(AVG_RESULTS['mean_epoch_energy'])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # Fig 9
    ax1.plot(node_ids, AVG_RESULTS['mean_epoch_energy'][0, :], color=scheme_colors['LEACH'],
             linestyle='--', marker='o', markersize=6, label=scheme_labels[0])
    ax1.plot(node_ids, AVG_RESULTS['mean_epoch_energy'][1, :], color=scheme_colors['Fixed-LEACH'],
             linestyle='-', marker='s', markersize=6, label=scheme_labels[1])
    ax1.plot(node_ids, AVG_RESULTS['mean_epoch_energy'][2, :], color=scheme_colors['Proposed'],
             linestyle='-', marker='^', markersize=6, label=scheme_labels[2])
    ax1.axhline(theo_avg_line, color='k', linestyle=':', linewidth=2, label='Overall Average')

    ax1.set_title('Figure 9: Mean Energy Lost in one Epoch (Energy Fairness)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Node ID', fontsize=12)
    ax1.set_ylabel('Mean Energy Lost per Epoch', fontsize=12)
    ax1.legend()
    ax1.grid(True, linestyle=':', alpha=0.5)

    # Fig 10
    ax2.plot(node_ids, AVG_RESULTS['sq_error'][0, :], color=scheme_colors['LEACH'],
             linestyle='--', marker='o', markersize=6, label=scheme_labels[0])
    ax2.plot(node_ids, AVG_RESULTS['sq_error'][1, :], color=scheme_colors['Fixed-LEACH'],
             linestyle='-', marker='s', markersize=6, label=scheme_labels[1])
    ax2.plot(node_ids, AVG_RESULTS['sq_error'][2, :], color=scheme_colors['Proposed'],
             linestyle='-', marker='^', markersize=6, label=scheme_labels[2])

    ax2.set_title('Figure 10: Squared Error from Average Epoch Energy (Energy Variance)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Node ID', fontsize=12)
    ax2.set_ylabel('Squared Error', fontsize=12)
    ax2.legend()
    ax2.grid(True, linestyle=':', alpha=0.5)

    plt.tight_layout(pad=3.0)


    ## 📉 Figure 11: Std Dev of Residual Energy
    num_epochs = AVG_RESULTS['std_dev_residual'].shape[1]
    epoch_axis = np.arange(1, num_epochs + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epoch_axis, AVG_RESULTS['std_dev_residual'][0, :], color=scheme_colors['LEACH'],
             linestyle='-', marker='o', linewidth=2, markersize=6, label=scheme_labels[0])
    plt.plot(epoch_axis, AVG_RESULTS['std_dev_residual'][1, :], color=scheme_colors['Fixed-LEACH'],
             linestyle='--', marker='s', linewidth=2, markersize=6, label=scheme_labels[1])
    plt.plot(epoch_axis, AVG_RESULTS['std_dev_residual'][2, :], color=scheme_colors['Proposed'],
             linestyle='-', marker='^', linewidth=2, markersize=6, label=scheme_labels[2])

    plt.title('Figure Standard Deviation of Residual Energy', fontsize=14, fontweight='bold')
    plt.xlabel('Number of Epoch', fontsize=12)
    plt.ylabel('Standard Deviation', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()



    if 'data_sent_to_bs' in AVG_RESULTS:
        plt.figure(figsize=(10, 6))

        plt.plot(rounds, AVG_RESULTS['data_sent_to_bs'][0, :], color=scheme_colors['LEACH'],
                linestyle='-', linewidth=2, label=scheme_labels[0])
        plt.plot(rounds, AVG_RESULTS['data_sent_to_bs'][1, :], color=scheme_colors['Fixed-LEACH'],
                linestyle='--', linewidth=2, label=scheme_labels[1])
        plt.plot(rounds, AVG_RESULTS['data_sent_to_bs'][2, :], color=scheme_colors['Proposed'],
                linestyle='-', marker='D', markersize=4, linewidth=2, 
                markevery=max(1, int(PARAMS['MAX_ROUNDS']/20)), label=scheme_labels[2])

        plt.title('New Fig A: Data Sent to Base Station (Throughput)', fontsize=14, fontweight='bold')
        plt.xlabel('Rounds', fontsize=12)
        plt.ylabel('Data Sent (bits)', fontsize=12)
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.5)
        plt.tight_layout()
    else:
        print("[Warning] Skipping New Fig A: 'data_sent_to_bs' missing in AVG_RESULTS.")

    

    

    plt.show()
