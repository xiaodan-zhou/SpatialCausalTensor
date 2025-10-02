import time
import statsmodels.api as sm
from tensorly.tenalg import kronecker, multi_mode_dot
from pykrige.uk import UniversalKriging
import numpy as np
import tensorly as tl

########################################################################################################################
########################################################################################################################

class KrigingCompletion():
    def __init__(self, Y, mask, Z = None, coords=None):
        self.Y, self.mask, self.Z = Y, mask, Z
        self.N, self.B, self.R = self.Y.shape
        self.K = int(np.log2(self.B))
        self.method_name = "Kriging"
        self.coords = coords

    def fit(self):
        t0 = time.time()

        ## Create grid coordinates
        if self.coords is None:
            use_grid = True
            grid_size = int(np.sqrt(self.N))
            x_coords = np.arange(grid_size)
            y_coords = np.arange(grid_size)
            x_mesh, y_mesh = np.meshgrid(x_coords, y_coords)

            coords = np.column_stack((x_mesh.ravel(), y_mesh.ravel()))

            ## Define the grid for prediction
            x_pred = np.linspace(0, grid_size - 1, grid_size)
            y_pred = np.linspace(0, grid_size - 1, grid_size)
        else:
            use_grid = False
            coords = self.coords
            x_pred, y_pred = self.coords[:, 0], self.coords[:, 1]

        ## Create the observed tensor containing NA
        Y_tensor_na = self.Y.copy()
        Y_tensor_na[self.mask == 0] = np.nan

        theta_hat = np.zeros(self.Y.shape)

        ## Loop over exposure and outcome pairs to fill missing
        for b in range(self.B):
            for r in range(self.R):
                Y_mat_na = Y_tensor_na[:, b, r]

                ## Filter out the missing Y values for training kriging
                valid_indices = ~np.isnan(Y_mat_na.ravel())
                coords_valid = coords[valid_indices, :]
                Y_valid = Y_mat_na.ravel()[valid_indices]

                if self.Z is not None:
                    Z_valid = self.Z[valid_indices]
                else:
                    Z_valid = None

                ## Perform Universal Kriging on the valid data
                uk = UniversalKriging(
                    x=coords_valid[:, 0], y=coords_valid[:, 1], z=Y_valid,
                    variogram_model="gaussian", nlags=3,
                    drift_terms=["external_drift"], external_drift=Z_valid
                )

                if use_grid:
                    z_pred, _ = uk.execute('grid', x_pred, y_pred)
                    theta_hat[:, b, r] = z_pred.flatten()
                else:
                    z_pred, _ = uk.execute('points', x_pred, y_pred)
                    theta_hat[:, b, r] = z_pred.flatten()

        t1 = time.time()
        self.runtime = t1 - t0
        self.theta_hat = theta_hat
        return


class RegressionCompletion():
    def __init__(self, Y_tensor, Y_obs, A_vector, Z):
        self.theta_hat = np.zeros_like(Y_tensor)
        self.N, self.B, self.R = Y_tensor.shape

        self.Y_obs, self.A_vector, self.Z = Y_obs, A_vector, Z
        self.K = int(np.log2(self.B))
        self.method_name = "Regression"

    def fit(self):
        A_matrix = np.eye(self.B)[self.A_vector]

        for r in range(self.R):
            Y = self.Y_obs[:, r]
            X = np.column_stack((A_matrix, self.Z))
            outcome_model = sm.OLS(Y, X).fit()

            for b in range(self.B):
                A_matrix_new = np.zeros_like(A_matrix)
                A_matrix_new[:, b] = 1
                X_new = np.column_stack((A_matrix_new, self.Z))
                self.theta_hat[:, b, r] = outcome_model.predict(X_new)
        return


########################################################################################################################
########################################################################################################################
def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))  # for numerical stability
    return e_x / e_x.sum(axis=1, keepdims=True)

def binary_to_decimal(vec, K):
    """
    Convert a binary vector (list or array) to its decimal representation.
    e.g. input is vec = [1,0,0], K = 3, output is 4
    """
    binary_count = np.array([pow(2, power_value) for power_value in range(K)])[::-1]
    return (binary_count * vec).sum()

def decimal_to_binary(scal, K):
    """
    Convert a decimal integer to its binary vector representation of length K
    e.g. input is scal = 4, K = 3, output is [1,0,0]
    """
    return np.array([int(a) for a in (bin(scal)[2:].zfill(K))])

########################################################################################################################
## A_matrix is (N, K)
## mask is A_tensor
########################################################################################################################

def A_matrix_to_A_vector(A):
    """
    Convert treatment matrix A to integer labels using binary-to-decimal conversion.
    A is input treatment tensor of shape (N, B, R)
    convert treatment in i-th row into an integer by repeatatively using binary_to_decimal()
    """
    N, K = A.shape
    labels = np.array([binary_to_decimal(A[i, :], K) for i in range(N)])
    return labels

def A_matrix_to_A_tensor(A, R):
    """
    A is binary treatment matrix (N, K)
    Create mask (N, B, R) to differentiate observed (mask=1) and unobserved (mask=0) outcome
    """
    N, K = A.shape
    B = int(2 ** K)

    labels = A_matrix_to_A_vector(A)

    b_values = np.arange(B)
    mask_bool = (labels[:, np.newaxis] == b_values).astype(int)
    mask = np.repeat(mask_bool[:, :, np.newaxis], R, axis=2)
    return mask

def A_vector_to_A_tensor(labels, K, R):
    N = len(labels)
    B = int(2**K)
    mask = np.zeros((N, B, R), dtype=int)
    mask[np.arange(N), labels, :] = 1
    return mask

def A_tensor_to_A_vector(mask):
    A_mat = mask[:, :, 0]
    A_vector = np.argmax(A_mat, axis=1)
    return A_vector

########################################################################################################################
########################################################################################################################
def A_prob_mat_to_tensor(A_prob_NK, R):
    """
    A_prob is matrix (N, K)
    output A_prob_tensor is tensor (N, B, R)
    """
    N, K = A_prob_NK.shape
    B = 2**K
    A_prob_NB = A_prob_NK_to_NB(A_prob_NK)
    A_prob_tensor = A_prob_NB[:, :, np.newaxis] * np.ones(R)
    return A_prob_tensor

def A_prob_NK_to_NB(A_prob_NK):
    """
    A_prob is matrix (N, K)
    A_prob_NB is tensor (N, B)
    """
    N, K = A_prob_NK.shape
    B = 2 ** K

    A_prob_NB = np.zeros((N, B), dtype='float')
    for b in range(B):
        mask_true = decimal_to_binary(b, K) == 1
        b_probs = np.where(mask_true, A_prob_NK, 1 - A_prob_NK)
        b_prob_product = np.prod(b_probs, axis=1)
        A_prob_NB[:, b] = b_prob_product

    return A_prob_NB

def A_prob_NB_to_NK(A_prob_NB):
    """
    A_prob_NB: (N, B)
    Return estimated A_prob_NK: (N, K)
    """
    N, B = A_prob_NB.shape
    K = int(np.log2(B))

    A_prob_NK = np.zeros((N, K))

    for k in range(K):
        # For each position k, we average over bits where that bit is 1
        mask_k1 = np.array([decimal_to_binary(b, K)[k] for b in range(B)])
        weighted_k1 = A_prob_NB[:, mask_k1 == 1].sum(axis=1)
        A_prob_NK[:, k] = weighted_k1
    return A_prob_NK


########################################################################################################################\
## Y_obs is (N, R)
########################################################################################################################
def Y_obs_to_Y_tensor(Y_obs, A_vector, K):
    N, R = Y_obs.shape
    B = 2**K
    Y_tensor = np.full((N, B, R), np.nan, dtype='float')
    Y_tensor[np.arange(N), A_vector, :] = Y_obs
    return Y_tensor

def Y_tensor_to_Y_obs(Y_tensor, A_vector):
    N = Y_tensor.shape[0]
    Y_obs = Y_tensor[range(N), A_vector, :]
    return Y_obs

########################################################################################################################
########################################################################################################################
def create_projection_matrix(X, add_constant=True):
    if isinstance(X, list):
        X = [x for x in X if x is not None]

        if len(X) == 0:
            return None

        X = np.hstack(X)
        if add_constant:
            constant_column = np.ones((X.shape[0], 1))
            X = np.hstack((X, constant_column))

    if X is None:
        return None

    ## P = X @ np.linalg.pinv(X.T @ X) @ X.T
    P = X @ np.linalg.pinv(X)
    return P

# ########################################################################################################################
# ########################################################################################################################
def rook_neighborhood(loc_list, manhattan_distance=1):
    diffs = np.abs(loc_list[:, None, :] - loc_list[None, :, :])             ## (n, n, 2)
    sum_diffs = np.sum(diffs, axis=2)                                       ## (n, n)

    A = ((sum_diffs >= 1) & (sum_diffs <= manhattan_distance)).astype(int)
    D = np.diag(A.sum(axis=1))
    R = D - A                                                               ## (n, n) adjacency matrix
    return R

def kernel_smoothing_matrix(loc_list, phi):
    ## Return kernel smoothing matrix W
    ## loc_list is list of [[0,0], [0,1], ..., [1,0], [1,1], ... [n,n]]
    ## phi is bandwidth

    loc_array = np.array(loc_list)
    distance_matrix = np.linalg.norm(loc_array[:, np.newaxis, :] - loc_array[np.newaxis, :, :], axis=2)

    weight_matrix = np.exp(-distance_matrix ** 2 / phi ** 2)        ## Gaussian kernel
    weight_matrix /= weight_matrix.sum(axis=1, keepdims=True)       ## Normalize rows to sum to 1
    return weight_matrix


def data1(N, K, R, d, r1, r2, r3, snr, Rep,
          spatial_factor_u1=5,
          log_odds_max=2,
          max_eigen=20,
          manhattan_distance=1
          ):
    """
    N is the number of locations
    K is the number of treatments
    R is the number of outcomes
    d is the number of covariates
    B is the number of all combination of treatments, B=2^K
    Q is the adjacency matrix
    V is the eigenvector matrix of Q
    Y is potential outcomes of shape (N, B, R)
    A is treatments of shape (N, K)
    A_vector is treatment of length N
        e.g. if K=3, then element of A_vector is in {0,1,...,7}
    Z is covariates of shape (N, d)
    snr is signal-noise ratio = var(theta)/var(error)
    """

    data_setting = {
        'data_name': 'data1',
        'N': N,
        'K': K,
        'R': R,
        'd': d,
        'r1_true': r1,
        'r2_true': r2,
        'r3_true': r3,
        'snr': snr,
        'Rep': Rep,
        'manhattan_distance': manhattan_distance,
        'spatial_factor_u1': spatial_factor_u1,
        'log_odds_max': log_odds_max,
        'max_eigen': max_eigen
    }

    ## we set param_seed so that Theta is the same for given the same (N, K, R)
    ## we set error_seed so that error terms and missing pattern are different given the same Theta
    param_seed = int(str(d+r1+r2+r3) + str(int(spatial_factor_u1)) + str(int(snr)) + str(int(np.max(log_odds_max))))
    error_seed = int(str(param_seed) + str(Rep))

    B = int(2**K)
    grid_size = int(np.sqrt(N))
    loc_list = np.array([(i, j) for i in range(grid_size) for j in range(grid_size)])

    ######## fixed for any Rep ########
    state = np.random.get_state()
    np.random.seed(param_seed)

    Y_tensor = np.zeros((N, B, R), dtype='float')
    A_nk = np.zeros((N, K), dtype='int')

    U1_sp = np.zeros(shape=(N, 1))

    Q = rook_neighborhood(loc_list, manhattan_distance=manhattan_distance)
    V, eigenV, _ = np.linalg.svd(Q)

    V_flip = V[:, ::-1]

    coeffs = np.exp(-0.6 * np.arange(1, max_eigen+1))
    key_eigens = np.argsort(coeffs)[::-1].tolist()

    U1_sp = V_flip[:,:max_eigen] @ coeffs.reshape((-1, 1)) ## note here the last part are the smoothed
    U1_sp = U1_sp / np.std(U1_sp)

    data_setting['key_eigens'] = key_eigens

    Z = np.random.normal(loc=0.0, scale=0.5, size=(N, d))
    coef_ZU1 = np.random.uniform(low=0, high=1, size=(d, r1))
    U1_non_sp = Z @ coef_ZU1

    var_u1_non_sp = np.var(U1_non_sp)
    var_u1_sp = var_u1_non_sp * spatial_factor_u1
    U1_sp = U1_sp * np.sqrt(var_u1_sp)

    U1 = U1_non_sp + U1_sp
    U2 = np.random.normal(size=(B, r2), scale=1, loc=0)
    U3 = np.random.normal(size=(R, r3), scale=1, loc=0)
    Core = np.random.normal(size=(r1, r2, r3), loc=0, scale=1)

    theta_true = multi_mode_dot(Core, [U1, U2, U3])
    Core = Core / np.sqrt(np.mean(theta_true**2))
    theta_true = multi_mode_dot(Core, [U1, U2, U3])

    coef_ZA = np.zeros((d, B))
    a = np.linspace(start=0, stop=1, num=B) - np.mean(np.linspace(start=0, stop=1, num=B))
    for dd in np.arange(d):
        a = np.array(a[1:].tolist() + a[[0]].tolist())
        coef_ZA[dd, :] = a
    Z_non = Z @ coef_ZA

    a = (np.linspace(start=0, stop=1, num=B) - np.mean(np.linspace(start=0, stop=1, num=B))) * spatial_factor_u1
    Z_sp = (U1_sp - np.mean(U1_sp)) @ a.reshape((1, B))

    var_sp = np.var(Z_non) * spatial_factor_u1
    Z_sp = Z_sp / np.std(Z_sp) * np.sqrt(var_sp)

    log_odds = Z_non + Z_sp
    log_odds = log_odds / np.max(log_odds) * log_odds_max

    A_prob_NB = softmax(log_odds)
    A_prob = A_prob_NB_to_NK(A_prob_NB)

    A_prob_tensor = A_prob_mat_to_tensor(A_prob, R)

    ######## varies for any Rep ########
    np.random.seed(error_seed)

    A_vector = np.array([np.random.choice(B, p=A_prob_NB[i]) for i in range(N)])
    mask = A_vector_to_A_tensor(A_vector, K, R)

    err_var = np.var(theta_true) / snr
    error = np.random.normal(loc=0, scale=np.sqrt(err_var), size=(N, B, R))

    ## Generate all potential outcomes
    Y_tensor[:, :, :] = theta_true + error
    Y_obs = Y_tensor_to_Y_obs(Y_tensor, A_vector)

    np.random.set_state(state)

    return (theta_true, U1, U2, U3, Core,
            Y_tensor, Y_obs,
            A_vector, mask, A_prob, A_prob_tensor, log_odds,
            Q, Z, V, eigenV,
            data_setting, loc_list, U1_non_sp, U1_sp, Z_non, Z_sp, key_eigens)




########################################################################################################################
########################################################################################################################
def hosvd_cross_walk(core, u1, u2, u3, r1, r2, r3):
    theta = multi_mode_dot(core, [u1, u2, u3])
    _, core, u1, u2, u3 = hosvd(theta, r1, r2, r3)
    return core, u1, u2, u3


def hosvd(theta, r1, r2, r3):
    theta_unf1 = tl.unfold(theta, mode=0)
    U1_hat, _, _ = np.linalg.svd(theta_unf1, full_matrices=False)
    U1_hat = U1_hat[:, :r1]

    theta_unf2 = tl.unfold(theta, mode=1)
    U2_hat, _, _ = np.linalg.svd(theta_unf2, full_matrices=False)
    U2_hat = U2_hat[:, :r2]

    theta_unf3 = tl.unfold(theta, mode=2)
    U3_hat, _, _ = np.linalg.svd(theta_unf3, full_matrices=False)
    U3_hat = U3_hat[:, :r3]

    Core_hat = multi_mode_dot(theta, [U1_hat.T, U2_hat.T, U3_hat.T])
    theta_hat = multi_mode_dot(Core_hat, [U1_hat, U2_hat, U3_hat])

    return theta_hat, Core_hat, U1_hat, U2_hat, U3_hat


def execute_projection(P, X):
    if P is None:
        return X
    return P @ X


def relative_mse(a_true, a_hat_info):
    if isinstance(a_hat_info, list) or isinstance(a_hat_info, tuple):
        Core, U1, U2, U3 = a_hat_info
        a_hat = multi_mode_dot(Core, [U1, U2, U3])
    else:
        a_hat = a_hat_info

    denom = np.sum((a_true) ** 2)

    if denom == 0.:
        return np.nan

    nmse = np.sum((a_true - a_hat) ** 2) / denom
    return nmse


