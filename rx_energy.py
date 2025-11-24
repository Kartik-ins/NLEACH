"""
rx_energy.py
Radio energy model for reception
"""

def rx_energy(L, E_elec):
    """
    Calculate reception energy.
    
    Parameters:
    -----------
    L : float
        Packet size in bits
    E_elec : float
        Electronics energy (J/bit)
    
    Returns:
    --------
    E_rx : float
        Reception energy
    """
    E_rx = E_elec * L
    return E_rx
