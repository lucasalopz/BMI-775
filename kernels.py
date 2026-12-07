import numpy as np
import scipy.sparse as sps

def moving_window_matrix(n, window, normalize=True):
    """
    Construct an n x n moving-window matrix.

    window: actual number of bins in the window.
    normalize: normalize rows to sum to 1 (moving average).
    """

    if window < 1:
        raise ValueError("Window must be positive.")

    
    offsets = range(-(window // 2), window - window // 2)

    valid = [(k, np.ones(n - abs(k)))
             for k in offsets if abs(k) < n]

    W = sps.diags(
        [v for k, v in valid],
        [k for k, v in valid],
        shape=(n, n),
        format="csr"
    )

    if normalize:
        row_sums = np.asarray(W.sum(axis=1)).ravel()
        W = sps.diags(1.0 / row_sums) @ W

    return W.tocsr()
    
def apply_moving_window(W, M):
    """
    params 
    W: moving window matrix
    M: input matrix
    """
    return W @ M @ W.T

#####################################################################
def to_transition(mtogether):
    sums=mtogether.sum(axis=1)
    #make the ones that are 0, so that we don't divide by 0                                                
    sums[sums==0.0]=1.0
    D = sps.spdiags(1.0/sums.flatten(), [0], mtogether.shape[0], mtogether.shape[1], format='csr')
    return D.dot(mtogether)

def random_walk(m_input,t):
    #return m_input.__pow__(t)
    #return np.linalg.matrix_power(m_input,t)
    return m_input.__pow__(t)


#####################################################################

### For KR normalization, see HCMB file. 
# from HCMB import NormalizeKnightRuizV2
# E_kr, min, max = NormalizeKnightRuizV2(M.toarray())

