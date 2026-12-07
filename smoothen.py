import numpy as np
from scipy.sparse import coo_matrix
from kernels import * 
from utility import create_bed, save_contacts, import_data
import argparse
from HCMB import krnorm2_sparse

from pathlib import Path

def smoothen(M, N, experiment_name):
    
    # create output_dir if none exists
    Path(f"simulation/N{N}/output/smoothed").mkdir(parents=True, exist_ok=True)

    # KR normalization
    M_kr = krnorm2_sparse(M)  ### remove this step for real data; I can't densify a complete chromosome of real data! 
    
    sps.save_npz(f"simulation/N{N}/output/smoothed/{experiment_name}_KRnorm", M_kr)
    T = to_transition(M_kr)

    # Random walks
    T_power = T.copy()
    RW_SMOOTHED = []
    for t in range(2, 5):
        T_power = T_power @ T
        T_power_csr = T_power.tocsr()
        sps.save_npz(f"simulation/N{N}/output/smoothed/{experiment_name}_randomwalk{t}.npz", T_power_csr)
        RW_SMOOTHED.append(T_power_csr)

    # Moving Window
    MW_SMOOTHED = []
    for window in [2, 4, 7]:
        W = moving_window_matrix(N, window)
        W_smoothed = apply_moving_window(W, M_kr)
        sps.save_npz(f"simulation/N{N}/output/smoothed/{experiment_name}_movingwindow{window}.npz", W_smoothed)
        MW_SMOOTHED.append(W_smoothed)
        
    return M_kr, RW_SMOOTHED, MW_SMOOTHED