"""
tx_energy.py
Radio energy model for transmission
"""

def tx_energy(L, d, E_elec, E_fs, E_mp, d_0):
    """
    Calculate transmission energy based on distance.
    
    Parameters:
    -----------
    L : float
        Packet size in bits
    d : float
        Distance to transmit
    E_elec : float
        Electronics energy (J/bit)
    E_fs : float
        Free space amplifier energy (J/bit/m^2)
    E_mp : float
        Multipath amplifier energy (J/bit/m^4)
    d_0 : float
        Crossover distance
    
    Returns:
    --------
    E_tx : float
        Total transmission energy
    """
    E_tx_elec = E_elec * L
    
    if d < d_0:
        E_tx_amp = E_fs * L * (d ** 2)
    else:
        E_tx_amp = E_mp * L * (d ** 4)
    
    E_tx = E_tx_elec + E_tx_amp
    return E_tx
