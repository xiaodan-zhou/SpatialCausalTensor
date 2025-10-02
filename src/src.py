import platform
import matplotlib.pyplot as plt
import time
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import root
from scipy.special import expit
from sklearn.model_selection import KFold
import tensorly as tl
from tensorly.decomposition import tucker
from sklearn.decomposition import TruncatedSVD
from tensorly.tenalg import kronecker, multi_mode_dot
from tensorly import tucker_to_tensor
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso
from sklearn.ensemble import RandomForestClassifier
import logging
import itertools

if platform.system() == "Darwin":
    from src.utils import *
else:
    from utils import *

########################################################################################################################
MU_MAX = 10
L_MAX = 20
CHECK_INTERVAL = 1000

logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)

class SpatialCausalTensorCompletion():
    def __init__(self, Y, mask, weight=None, Z=None, V=None, Q=None, theta_true=None,
                 stepsize=0.05, max_niter=10000, tol=1e-5, verbose=True, n_folds=5, seed=24,
                 r1_list=[1], r2_list=[1], r3_list=[1], splines=None,
                 lam_u1_list=[0], lam_u2_list=[0], pct_eigen_list=[1.],
                 spline_list=None, early_stopping=False, n_cf=2, force_cv=False):
        """
        Input
            Data
                Y: Tensor of potential outcomes.
                mask: Mask of observed (True) and unobserved (False) outcomes.
                weight: Tensor of weight. If this is None, we use equal weight.
                Z: Matrix of measured covariates.
                Q: The adjacency matrix that captures the spatial neighboor structure.
                V: The eigenvector matrix of Q. It has N rows and <= N columns. The most smoothed is on the right.
                theta_true: the true tensor values (simulation study only).
            Model paramters
                r1, r2, r3: Tucker ranks.
                lam_u1_list: List of strength of penalty of spatial U1. We optimize by picking one of the them.
                pct_eigen_list: List of percentiles of eigenvectors to use. We optimize by picking one of the them.

        Intermediate
            V_flip: The most smoothed is on the left.

        Output

        """
        np.random.seed(seed)

        self.Y, self.mask = Y, mask
        if Z is not None:
            self.Z = np.array(Z)
        else:
            self.Z = None
        self.N, self.B, self.R = self.Y.shape
        self.NBR = self.N * self.B * self.R
        self.K = int(np.log2(self.B))
        self.Q = Q

        self.mask = self.mask.astype(bool)

        self.stepsize, self.max_niter, self.tol, self.verbose = stepsize, max_niter, tol, verbose
        self.r1_list, self.r2_list, self.r3_list = r1_list, r2_list, r3_list,
        self.lam_u1_list, self.lam_u2_list = lam_u1_list, lam_u2_list
        self.n_cf = n_cf
        self.force_cv = force_cv

        self.solver = None

        self.method_name = 'TC'
        if V is not None:
            self.V = V
            self.V_flip = V[:, ::-1] ## V_flip: The most smoothed is on the left.
            self.method_name = self.method_name + '-SP'
            self.SP = 1
        else:
            self.V = None
            self.SP = 0

        if self.Z is not None:
            self.method_name = self.method_name + '-CO'

        if splines is not None:
            self.pct_eigen_list = None
            self.spline_list, self.candidate_list, self.search_spline = splines, None, False
        else:
            ## get the cancidate lists, e.g. [[0,1,2],[3,4,5],[6,7,8]]
            if spline_list is not None:
                self.pct_eigen_list = None
                self.spline_list, self.candidate_list, self.search_spline = spline_list, None, False
            else:
                self.pct_eigen_list = pct_eigen_list
                self.spline_list, self.candidate_list, self.search_spline = self.get_spline_list(pct_eigen_list)

        self.n_folds = n_folds
        self.init_cv = [None for _ in range(self.n_folds)] # each list element is None or [core, u1, u2, u3]
        self.init_ = None                                  # this is None or [core, u1, u2, u3]
        self.runtime_cv = []
        self.iteration = [0 for _ in range(self.n_folds)]

        if weight is None:
            self.weight = np.ones((self.N, self.B, self.R)) / self.N * 2
        else:
            self.weight = weight
        self.weight_sqrt = np.sqrt(self.weight)

        self.mu_max = MU_MAX  ## regularization of U1 and U2, see paper
        self.L_max = L_MAX    ## regularization of Core, this is ||Core||_max

        self.theta_true = theta_true

        self.tuning_param_results_ = {'cv': {}, 'bic': {}}

    def _log(self, message, level=logging.INFO):
        if self.verbose:
            logging.log(level, message)


    def get_projection_matrix(self, spline):
        """
        Function to create a projection matrix, as 'filter' of U1 estimates.
            If includes a constant column by default.
            It check existence of covariate matrix V and include by default.
            It decide the eigenvectors to include based on paramter input (spline).
        """
        if self.Z is None:
            if self.V is None:
                return None
            else:
                if spline:
                    X = self.V_flip[:, spline]
                else:
                    return None
        else:
            if self.V is None:
                X = self.Z
            else:
                if spline:
                    X = np.hstack((self.Z, self.V_flip[:, spline]))
                else:
                    X = self.Z

        P = X @ np.linalg.pinv(X.T @ X) @ X.T
        return P


    def _update_factor_matrix_by_incoherence_assumption(self, UU, mu_max):
        ## Incoherent Tensor Parameter Assumption
        D1, D2 = UU.shape
        U_2max = np.sum(UU ** 2, axis=1) * D1 / D2
        exceeding_indices = U_2max > mu_max
        UU[exceeding_indices] *= mu_max / U_2max[exceeding_indices][:, None]
        return UU


    def _update_core_by_incoherence_assumption(self, Core, G_norm2_limit):
        G_norm2_max = np.array( \
            [np.linalg.norm(tl.unfold(Core, 0), ord=2),
             np.linalg.norm(tl.unfold(Core, 1), ord=2),
             np.linalg.norm(tl.unfold(Core, 2), ord=2)]).max()
        Core = Core / G_norm2_max * G_norm2_limit
        return Core.copy()


    def _check_rank(self, r1=None, r2=None, r3=None, spline=None):
        r1 = r1 if r1 is not None else min(self.r1_list)
        r2 = r2 if r2 is not None else min(self.r2_list)
        r3 = r3 if r3 is not None else min(self.r3_list)

        if spline is not None:
            effective_param = self._compute_effective_param(r1, r2, r3, spline)
            if self.N * self.R < effective_param:
                return False

        if (self.N >= r1 and self.B*self.R >= r1*r2*r3 and
                self.B >= r2 and self.N*self.R >= r1*r2*r3 and
                self.R >= r3 and self.N*self.B >= r1*r2*r3
        ):
            return True
        else:
            return False


    def _check_convergence(self, loss_pre, loss_post):
        relative_change = np.abs(loss_pre - loss_post) / loss_pre
        return relative_change < self.tol


    def _compute_effective_param(self, r1, r2, r3, spline):
        q = (self.Z.shape[1] if self.Z is not None else 0) + (len(spline) if spline is not None else 0)

        if q == 0:
            effective_param = (self.N - r1) * r1 + (self.B - r2) * r2 + (self.R - r3) * r3 + r1 * r2 * r3
        else:
            effective_param = q * r1 + (self.B - r2) * r2 + (self.R - r3) * r3 + r1 * r2 * r3
        return effective_param


    def _store_result(self, criterion, r1, r2, r3, spline, lam, **kwargs):
        if spline:
            spline = tuple(sorted(set(spline)))
        else:
            spline = ()

        key = (r1, r2, r3, spline, lam)
        print(key)
        result = {key: kwargs}

        self.tuning_param_results_[criterion].update(result)
        return result[key]


    def _find_result(self, criterion, r1, r2, r3, spline, lam):
        if spline:
            spline = tuple(sorted(set(spline)))
        else:
            spline = ()

        key = (r1, r2, r3, spline, lam)

        result_dict = self.tuning_param_results_.get(criterion, {})
        if result_dict.keys():
            if key in result_dict.keys():
                return result_dict[key]
        return None


    def _compute_bic(self, Core, U1, U2, U3, spline, mask):
        theta_hat = multi_mode_dot(Core, [U1, U2, U3])

        N, r1 = U1.shape
        B, r2 = U2.shape
        R, r3 = U3.shape

        effective_param = self._compute_effective_param(r1, r2, r3, spline)
        data_point = N*R
        penalty = effective_param * np.log(data_point) / data_point

        loss = np.sum(self.weight * mask * (self.Y - theta_hat) ** 2) / np.sum(self.weight * mask)

        return loss + penalty


    def _find_max_valid_rank(self):
        combinations = list(itertools.product(self.r1_list, self.r2_list, self.r3_list))
        combinations_sorted = sorted(combinations, key=lambda x: sum(x), reverse=True)
        for r1, r2, r3 in combinations_sorted:
            if self._check_rank(r1, r2, r3):
                return r1, r2, r3
        raise ValueError("No valid rank combination found.")


    def _find_random_valid_rank(self):
        """
        randomly choose a rank combination, or return the lowest one.
        """
        max_attempts = 100
        attempts = 1
        while attempts < max_attempts:
            r1 = np.random.choice(self.r1_list)
            r2 = np.random.choice(self.r2_list)
            r3 = np.random.choice(self.r3_list)
            if self._check_rank(r1, r2, r3):
                return r1, r2, r3
            attempts += 1

        r1 = np.min(self.r1_list)
        r2 = np.min(self.r2_list)
        r3 = np.min(self.r3_list)
        if self._check_rank(r1, r2, r3):
            return r1, r2, r3
        raise ValueError("No valid rank combination found.")


    def get_init(self, r1, r2, r3, share_init=False, kfold=None, mask=None):
        """
        If we do not use share_init
            we create init by hosvd. This is the DEFAULT across the whole class.
        Otherwise
            we create init by hosvd_cross_walk.

        If we are running for cross validation
            we need to init such that the hidden folds are not used (those != kfold)
            for 5-fold cross validation, we have five sets of initial values per fold.
            When 'kfold' is given, 'mask' is required.
        """
        if not share_init:
            if kfold is not None:
                tensor_to_decomp = self.Y * mask * self.weight
                _, core, u1, u2, u3 = hosvd(tensor_to_decomp, r1, r2, r3)
            else:
                tensor_to_decomp = self.Y * self.mask * self.weight
                _, core, u1, u2, u3 = hosvd(tensor_to_decomp, r1, r2, r3)
            return core, u1, u2, u3

        if kfold is not None:
            if self.init_cv[kfold] is not None:
                core, u1, u2, u3 = self.init_cv[kfold]
                return hosvd_cross_walk(core, u1, u2, u3, r1, r2, r3)
            else: ## init empty
                tensor_to_decomp = self.Y * mask * self.weight
                _, core, u1, u2, u3 = hosvd(tensor_to_decomp, r1, r2, r3)
        else:
            if self.init_:
                core, u1, u2, u3 = self.init_
                return hosvd_cross_walk(core, u1, u2, u3, r1, r2, r3)
            else: ## init empty
                tensor_to_decomp = self.Y * self.mask * self.weight
                _, core, u1, u2, u3 = hosvd(tensor_to_decomp, r1, r2, r3)
        return core, u1, u2, u3


    def save_init(self, core, u1, u2, u3, kfold=None, force=False):
        """
        Supporting function of get_init()
        """
        if force:
            if kfold is not None:
                self.init_cv[kfold] = [core, u1, u2, u3]
            else:
                self.init_ = [core, u1, u2, u3]
        else:
            if kfold is not None:
                if self.init_cv[kfold] is None:
                    self.init_cv[kfold] = [core, u1, u2, u3]
            else:
                if self.init_ is None:
                    self.init_ = [core, u1, u2, u3]
            return


    def get_spline_list(self, pct_eigen_list):
        """
        the third element means
            False means NO need to tune spline
            True means need to tune spline
        """
        if pct_eigen_list is None:
            return None, None, False
        ## e.g. [[0,1,2], [0,1,2,3,4,5], [0,1,2,3,4,5,6,7,8]]
        spline_list = [get_integer_range(self.N, 0, pct_high) for pct_high in pct_eigen_list]

        spline_list_unique = [] # # Filters out duplicate lists
        for val in spline_list:
            if val not in spline_list_unique:
                spline_list_unique.append(val)
        spline_list = spline_list_unique.copy()

        spline_list = [item for item in spline_list if item]  # Filters out any empty lists

        ## e.g. [[0,1,2], [3,4,5], [6,7,8]]
        candidate_list = [spline_list[0]] + [list(set(spline_list[i + 1]) - set(spline_list[i])) \
                                             for i in range(len(spline_list) - 1)]

        if len(candidate_list) == 1:
            return spline_list[0], candidate_list[0], False # list
        return spline_list, candidate_list, True            # list of list

    def _gradient_optimization(self, r1, r2, r3, spline, lam,
                               core_init=None, u1_init=None, u2_init=None, u3_init=None,
                               mask=None, finalize=False, get_loss_history=False):
        """
        Run optimization using gradient descent with specified parameters, r1, r2, r3, spline, lam.
        No parameter selection here.

        If input spline is a float, we set splines by spline = get_integer_range(self.N, 0, spline).
        If input spline is a list (or None), we use the list directly
        """

        P_U1 = self.get_projection_matrix(spline)

        if core_init is None:
            _, Core, U1, U2, U3 = hosvd(self.Y * self.mask * self.weight, r1, r2, r3)
        else:
            Core = core_init.copy()
            U1 = u1_init.copy()
            U2 = u2_init.copy()
            U3 = u3_init.copy()

        U1 = execute_projection(P_U1, U1)

        if mask is None:
            mask = self.mask
            verbose = True
        else: ## if CV, skip printing details.
            verbose = False

        iter_history = list(range(self.max_niter))
        loss_history = []
        mse_history = []
        mse_observed_history = []
        mse_missing_history = []

        NBR = self.N*self.B*self.R
        G_norm2_limit = self.L_max * np.sqrt(NBR / (self.mu_max ** 3 / 2 * (r1*r2*r3) ** (1 / 2)))

        denominator_of_loss = np.sum(self.weight * mask)

        for it in range(self.max_niter):

            # Compute the pre-iteration loss
            theta_pre = multi_mode_dot(Core, [U1, U2, U3])
            loss_pre = np.sum(self.weight * mask * (self.Y - theta_pre)**2) / denominator_of_loss

            ## Compute nabla_L
            nabla_L = - 2 / NBR * self.weight_sqrt * mask * (self.Y - theta_pre)

            nabla_L_unf1 = tl.unfold(nabla_L, mode=0)
            nabla_L_unf2 = tl.unfold(nabla_L, mode=1)
            nabla_L_unf3 = tl.unfold(nabla_L, mode=2)

            Core_unf0 = tl.unfold(Core, 0).T
            Core_unf1 = tl.unfold(Core, 1).T
            Core_unf2 = tl.unfold(Core, 2).T

            ## Update U1
            kron23 = kronecker([U2, U3])
            V1 = np.dot(kron23, Core_unf0)
            grad_U1 = np.dot(nabla_L_unf1, V1)

            U1 = U1 - self.stepsize * grad_U1
            U1 = execute_projection(P_U1, U1)

            U1 = self._update_factor_matrix_by_incoherence_assumption(U1, self.mu_max)

            ## Update U2
            kron13 = kronecker([U1, U3])
            V2 = np.dot(kron13, Core_unf1)
            grad_U2 = np.dot(nabla_L_unf2, V2)
            U2 = U2 - self.stepsize * grad_U2
            U2 = self._update_factor_matrix_by_incoherence_assumption(U2, self.mu_max)

            ## Update U3
            kron12 = kronecker([U1, U2])
            V3 = np.dot(kron12, Core_unf2)
            grad_U3 = np.dot(nabla_L_unf3, V3)
            U3 = U3 - self.stepsize * grad_U3

            ## Update Core
            grad_Core = multi_mode_dot(nabla_L, [U1.T, U2.T, U3.T])
            Core = Core - self.stepsize * grad_Core
            Core = self._update_core_by_incoherence_assumption(Core, G_norm2_limit)

            ## Compute the post-iteration loss
            theta_post = multi_mode_dot(Core, [U1, U2, U3])
            loss_post = np.sum(self.weight * mask * (self.Y - theta_post)**2) / denominator_of_loss

            loss_history.append(loss_post)
            if self.theta_true is not None:
                mse_history.append(relative_mse(self.theta_true, theta_post))
                mse_observed_history.append(relative_mse(self.theta_true[mask==True], theta_post[mask==True]))
                mse_missing_history.append(relative_mse(self.theta_true[mask==False], theta_post[mask==False]))

            if it % CHECK_INTERVAL == 0:
                self._log(f'{it}th iteration with loss: {np.round(loss_post, 5)} ')

            if self._check_convergence(loss_pre, loss_post):
                break

        if it == self.max_niter-1 and verbose:
            self._log(f'Stop: Reaching max_niter!')

        if finalize:
            self.final_niter = len(iter_history)
            self.r1_opt, self.r2_opt, self.r3_opt, self.spline_opt, self.lam_u1_opt = r1, r2, r3, spline, lam

            if spline is not None and spline != []:
                self.spline_n, self.spline_max = len(self.spline_opt), np.max(self.spline_opt)
            else:
                self.spline_n, self.spline_max = None, None

            self.Core, self.U1, self.U2, self.U3, self.theta_hat = \
                Core.copy(), U1.copy(), U2.copy(), U3.copy(), theta_post.copy()

            if self.theta_true is not None:
                self.mse = relative_mse(self.theta_true, self.theta_hat)
            else:
                self.mse = None

            self.loss = loss_post
            self.bic = self._compute_bic(Core, U1, U2, U3, self.spline_opt, self.mask)

            self.effective_param = self._compute_effective_param(self.r1_opt, self.r2_opt, self.r3_opt, self.spline_opt)
            self.data_point = self.N * self.R
            self.penalty = self.effective_param * np.log(self.data_point) / self.data_point

        if get_loss_history:
            return loss_post, Core.copy(), U1.copy(), U2.copy(), U3.copy(), loss_history

        return loss_post, Core.copy(), U1.copy(), U2.copy(), U3.copy()


    def _evaluation_BIC(self, r1, r2, r3, spline, lam, share_init=False):

        core_init, u1_init, u2_init, u3_init = self.get_init(r1, r2, r3, share_init=share_init)

        loss, Core, U1, U2, U3 = \
            self.opt_func(r1=r1, r2=r2, r3=r3, lam=lam, spline=spline,
                     core_init=core_init, u1_init=u1_init, u2_init=u2_init, u3_init=u3_init)

        bic = self._compute_bic(Core, U1, U2, U3, spline, self.mask)
        result = self._store_result(criterion='bic', r1=r1, r2=r2, r3=r3, lam=lam, spline=spline, bic=bic, loss=loss)
        return result


    def _evaluation_CV(self, r1, r2, r3, spline, lam, share_init=False):
        self._log(f'\tCross Validation with rank {r1, r2, r3} lam {lam} ({self.n_folds}-folds)')

        kf = KFold(n_splits=self.n_folds) # deterministic

        train_scores = []
        val_scores = []
        runtime_cv = [0 for _ in range(self.n_folds)]

        for i, (train_idx, val_idx) in enumerate(kf.split(self.Y)):
            t0 = time.time()

            mask_train = self.mask.copy()
            mask_val = self.mask.copy()

            mask_train[val_idx, :, :] = False
            mask_val[train_idx, :, :] = False

            core_init, u1_init, u2_init, u3_init = self.get_init(r1, r2, r3, share_init=share_init, kfold=i,
                                                                 mask=mask_train)

            _, Core_post, U1_post, U2_post, U3_post = \
                self.opt_func(r1=r1, r2=r2, r3=r3, lam=lam, spline=spline,
                         core_init=core_init, u1_init=u1_init, u2_init=u2_init, u3_init=u3_init,
                         mask=mask_train)

            theta_hat = multi_mode_dot(Core_post, [U1_post, U2_post, U3_post])

            train_scores.append(relative_mse(self.Y[mask_train==True], theta_hat[mask_train==True]))
            val_scores.append(relative_mse(self.Y[mask_val==True], theta_hat[mask_val==True]))

            if share_init and self.init_cv[i] is None:
                self.save_init(Core_post, U1_post, U2_post, U3_post, kfold=i)

            t1 = time.time()
            runtime_cv[i] += t1 - t0

        self.runtime_cv.append(runtime_cv)
        mean_val_score = np.mean(val_scores)

        result = self._store_result(criterion='cv', r1=r1, r2=r2, r3=r3, lam=lam, spline=spline,
                                    train_scores=train_scores, val_scores=val_scores, mean_val_score=mean_val_score)
        return result



    def _gradient_optimizationCV(self, r1, r2, r3, spline, lam,
                               core_init=None, u1_init=None, u2_init=None, u3_init=None,
                               mask=None, finalize=False, share_init=False):

        self._log(f'\tCross Validation with rank {r1, r2, r3} lam {lam} ({self.n_folds}-folds)')

        kf = KFold(n_splits=self.n_cf) # deterministic

        theta_hat = np.zeros_like(self.Y)

        for i, (train_idx, val_idx) in enumerate(kf.split(self.Y)):
            t0 = time.time()

            mask_train = self.mask.copy()
            mask_val = self.mask.copy()

            mask_train[val_idx, :, :] = False
            mask_val[train_idx, :, :] = False

            core_init, u1_init, u2_init, u3_init = self.get_init(r1, r2, r3, share_init=share_init, kfold=i,
                                                                 mask=mask_train)

            loss_post, Core_post, U1_post, U2_post, U3_post = \
                self._gradient_optimization(r1=r1, r2=r2, r3=r3, lam=lam, spline=spline,
                         core_init=core_init, u1_init=u1_init, u2_init=u2_init, u3_init=u3_init,
                         mask=mask_train)

            ## prediction
            theta_hat[val_idx, :, :] = multi_mode_dot(Core_post, [U1_post, U2_post, U3_post])[val_idx, :, :]

            if share_init and self.init_cv[i] is None:
                self.save_init(Core_post, U1_post, U2_post, U3_post, kfold=i)

        if finalize:
            self.iter_history = None
            self.final_niter = None

            self.r1_opt, self.r2_opt, self.r3_opt, self.spline_opt, self.lam_u1_opt = r1, r2, r3, spline, lam

            if spline is not None and spline != []:
                self.spline_n, self.spline_max = len(self.spline_opt), np.max(self.spline_opt)
            else:
                self.spline_n, self.spline_max = None, None

            self.theta_hat, self.Core, self.U1, self.U2, self.U3 = hosvd(theta_hat, r1, r2, r3)

            if self.theta_true is not None:
                self.mse = relative_mse(self.theta_true, self.theta_hat)
            else:
                self.mse = None

            self.loss = loss_post

            self.bic = self._compute_bic(self.Core, self.U1, self.U2, self.U3, self.spline_opt, self.mask)

            self.effective_param = self._compute_effective_param(self.r1_opt, self.r2_opt, self.r3_opt, self.spline_opt)
            self.data_point = self.N * self.R
            self.penalty = self.effective_param * np.log(self.data_point) / self.data_point

        return




    def _evaluation_wrapper(self, r1, r2, r3, spline, lam, criterion_rank, share_init=False):
        """
        wrapper so that the return is scalar.
        the return has different meanings, but both the lower the better when it comes to optimization.
        the return here is what we used to select model, so it has to be either CV or BIC results.
        both _evaluation_BIC and _evaluation_CV store results all the time.
        """
        if criterion_rank == 'cv':
            result = self._find_result('cv', r1, r2, r3, spline, lam)
            if result:
                return result['mean_val_score']
        else:
            result = self._find_result(criterion_rank, r1, r2, r3, spline, lam)
            if result:
                return result[criterion]

        if criterion_rank == 'bic':
            result = self._evaluation_BIC(r1=r1, r2=r2, r3=r3, spline=spline, lam=lam, share_init=share_init)
            return result[criterion]
        else: ## OR loss
            result = self._evaluation_CV(r1=r1, r2=r2, r3=r3, spline=spline, lam=lam, share_init=share_init)
            return result['mean_val_score']

    def _search_r1(self, r2_opt, r3_opt, spline_opt, lam_u1_opt, share_init=False):
        if not spline_opt:
            r1_list_use = self.r1_list
        else:
            r_mask = [self._check_rank(r1, r2_opt, r3_opt, spline_opt) for r1 in self.r1_list]
            r1_list_use = [rr for rr, mm in zip(self.r1_list, r_mask) if mm]

        if not self.force_cv:
            if len(r1_list_use) == 1:
                return r1_list_use[0]

        loss_list = [self._evaluation_wrapper(r1, r2_opt, r3_opt, spline_opt, lam_u1_opt,
                                              criterion_rank=self.criterion_rank,
                                              share_init=share_init) for r1 in r1_list_use]
        r1_opt = self.r1_list[np.argmin(loss_list)]

        print(f'loss_list {loss_list}')

        self._log(f'Rank r1 search completed. Ending ranks ({r1_opt} {r2_opt} {r3_opt}), \n History: rank {r1_list_use} \n\t {self.criterion_rank} {loss_list}')
        return r1_opt


    def _search_r2(self, r1_opt, r3_opt, spline_opt, lam_u1_opt, share_init=False):
        if not spline_opt:
            r2_list_use = self.r2_list
        else:
            r_mask = [self._check_rank(r1_opt, r2, r3_opt, spline_opt) for r2 in self.r2_list]
            r2_list_use = [rr for rr, mm in zip(self.r2_list, r_mask) if mm]

        if len(r2_list_use) == 1:
            return r2_list_use[0]

        loss_list = [self._evaluation_wrapper(r1_opt, r2, r3_opt, spline_opt, lam_u1_opt,
                                              criterion_rank=self.criterion_rank, share_init=share_init)
                     for r2 in r2_list_use]
        r2_opt = self.r2_list[np.argmin(loss_list)]

        self._log(f'Rank r2 search completed. Ending ranks ({r1_opt} {r2_opt} {r3_opt}), \t History: rank {r2_list_use} {self.criterion_rank} {loss_list}')
        return r2_opt


    def _search_r3(self, r1_opt, r2_opt, spline_opt, lam_u1_opt, share_init=False):
        if not spline_opt:
            r3_list_use = self.r3_list
        else:
            r_mask = [self._check_rank(r1_opt, r2_opt, r3, spline_opt) for r3 in self.r3_list]
            r3_list_use = [rr for rr, mm in zip(self.r3_list, r_mask) if mm]

        if len(r3_list_use) == 1:
            return r3_list_use[0]

        loss_list = [self._evaluation_wrapper(r1_opt, r2_opt, r3, spline_opt, lam_u1_opt,
                                              criterion_rank=self.criterion_rank, share_init=share_init)
                     for r3 in r3_list_use]
        r3_opt = self.r3_list[np.argmin(loss_list)]

        self._log(f'Rank r3 search completed. Ending ranks ({r1_opt} {r2_opt} {r3_opt}), \t History: rank {r3_list_use}, {self.criterion_rank} {loss_list}')
        return r3_opt


    def _search_lam(self, r1_opt, r2_opt, r3_opt, spline_opt, share_init=False):
        if len(self.lam_u1_list) == 1:
            return self.lam_u1_list[0]

        loss_list = [self._evaluation_wrapper(r1_opt, r2_opt, r3_opt, spline_opt, lam,
                                              criterion_rank='cv', share_init=share_init)
                     for lam in self.lam_u1_list]
        lam_u1_opt = self.lam_u1_list[np.argmin(loss_list)]

        self._log(f'Lambda search completed. Optimal lambda: {lam_u1_opt}, lam_u1_list {self.lam_u1_list}, {self.criterion_spline} History: {loss_list}')
        return lam_u1_opt

    def _progressive_optimization(self, r1, r2, r3, lam, spline=None,
                                       core_init=None, u1_init=None, u2_init=None, u3_init=None,
                                       mask=None, finalize=False):
        """
        Given speficied r1, r2, r3, lam, we select eigenvectors set from candidate_list.
        The parameter spline is only placeholder.
        The criterion_spline is 'bic' or 'loss'.
        We do not allow CV mostly because of the computational cost.
        """
        if mask is None:
            self._log(f'\t\tProgressive optimization with ranks {r1, r2, r3} lam {lam} finalize {finalize}.')
        else:
            self._log(f'\t\tProgressive optimization (cv-fold) with ranks {r1, r2, r3} lam {lam} finalize {finalize}.')

        if mask is None:
            mask = self.mask
            verbose = True
        else: ## if CV, skip printing details.
            verbose = False

        candidate_list = self.candidate_list
        spline_opt = []

        ### init
        if core_init is None:
            raise ValueError('core_init empty for _progressive_optimization')

        loss_pre, Core_pre, U1_pre, U2_pre, U3_pre = self._gradient_optimization(
            r1, r2, r3, spline_opt, lam,
            core_init=core_init, u1_init=u1_init, u2_init=u2_init, u3_init=u3_init,
            mask=mask)
        if U1_pre.shape[1] != r1 or U2_pre.shape[1] != r2 or U3_pre.shape[1] != r3:
            _, Core_pre, U1_pre, U2_pre, U3_pre = hosvd(multi_mode_dot(Core_pre, [U1_pre, U2_pre, U3_pre]), r1, r2, r3)

        bic_pre = self._compute_bic(Core_pre, U1_pre, U2_pre, U3_pre, spline_opt, mask)
        if self.theta_true is not None:
            mse_pre = relative_mse(self.theta_true, [Core_pre, U1_pre, U2_pre, U3_pre])
        else:
            mse_pre = None

        if self.criterion_spline == 'bic':
            criterion_pre = bic_pre
        else:
            criterion_pre = loss_pre

        if verbose:
            self._log(f'\t\tspline batch -- mse {mse_pre}.')


        if finalize:
            self.iter_history = list(range(self.max_niter))
            self.loss_history = []
            self.mse_history = []
            self.mse_observed_history = []
            self.mse_missing_history = []

        total_batch = len(candidate_list)
        for ii in range(total_batch):
            spline_update = [a for a in set(spline_opt + candidate_list[ii])]  ## set() to avoid duplicates

            _, Core_pre, U1_pre, U2_pre, U3_pre = hosvd(multi_mode_dot(Core_pre, [U1_pre, U2_pre, U3_pre]), r1, r2, r3)

            loss_post, Core_update, U1_update, U2_update, U3_update = self._gradient_optimization(
                r1, r2, r3, spline_update, lam,
                core_init=Core_pre, u1_init=U1_pre, u2_init=U2_pre, u3_init=U3_pre,
                mask=mask, finalize=False)

            bic_post = self._compute_bic(Core_update, U1_update, U2_update, U3_update, spline_update, mask)
            if self.theta_true is not None:
                mse_post = relative_mse(self.theta_true, [Core_update, U1_update, U2_update, U3_update])
            else:
                mse_post = None

            if self.criterion_spline == 'bic':
                criterion_post = bic_post
            else:
                criterion_post = loss_post

            self._store_result(criterion='bic', r1=r1, r2=r2, r3=r3, lam=lam, spline=spline_update, bic=bic_post,
                               loss=loss_post)

            if verbose:
                self._log(
                    f'\t\tspline batch {ii} / {total_batch} (spline max {max(spline_update)} len {len(spline_update)}) {
                    self.criterion_spline} {criterion_post} mse {mse_post}.')

            if criterion_post < criterion_pre:
                spline_opt = spline_update.copy()
                Core_pre = Core_update.copy()
                U1_pre = U1_update.copy()
                U2_pre = U2_update.copy()
                U3_pre = U3_update.copy()
                bic_pre = bic_post
                loss_pre = loss_post

                if self.criterion_spline == 'bic':
                    criterion_pre = bic_post
                else:
                    criterion_pre = loss_post

        if finalize:
            self._log('Finalizing in progressive_opt')

            spline = spline_opt

            self.r1_opt, self.r2_opt, self.r3_opt, self.spline_opt, self.lam_u1_opt = r1, r2, r3, spline, lam

            if spline is not None and spline != []:
                self.spline_n, self.spline_max = len(self.spline_opt), np.max(self.spline_opt)
            else:
                self.spline_n, self.spline_max = None, None

            self.Core, self.U1, self.U2, self.U3 = Core_pre.copy(), U1_pre.copy(), U2_pre.copy(), U3_pre.copy()
            self.theta_hat = multi_mode_dot(self.Core, [self.U1, self.U2, self.U3])

            if self.theta_true is not None:
                self.mse = relative_mse(self.theta_true, self.theta_hat)
            self.loss = loss_pre
            self.bic = self._compute_bic(self.Core, self.U1, self.U2, self.U3, self.spline_opt, mask)

            self.effective_param = self._compute_effective_param(self.r1_opt, self.r2_opt, self.r3_opt, self.spline_opt)
            self.data_point = self.N * self.R
            self.penalty = self.effective_param * np.log(self.data_point) / self.data_point

        return loss_pre, Core_pre.copy(), U1_pre.copy(), U2_pre.copy(), U3_pre.copy()


    def naive_spline(self, r1, r2, r3):
        """
        We choose one spline set out of the spline_list.
        We do this by fitting each models and select the one giving lowest 'loss' value.
        """
        start_time = time.time()
        self.criterion_spline = 'loss'

        loss_list = []
        for spline in self.spline_list:
            loss, Core, U1, U2, U3 = self._gradient_optimization(r1=r1, r2=r2, r3=r3, lam=0, spline=spline)
            loss_list.append(loss)

            theta = multi_mode_dot(Core, [U1, U2, U3])
            if self.theta_true is not None:
                mse = relative_mse(self.theta_true, theta)
            else:
                mse = None
            self._log(f"naive with max spline ({max(spline)}) give loss {loss} mse {mse}")

        spline_opt = self.spline_list[np.argmin(loss_list)]

        self._gradient_optimization(r1=r1, r2=r2, r3=r3, spline=spline_opt, lam=0, finalize=True)

        end_time = time.time()
        self.runtime = end_time - start_time
        self._log(f'runtime {self.runtime} final bic {self.bic} mse {self.mse} rank {self.r1_opt, self.r2_opt, self.r3_opt} spline {self.spline_opt}')

        return


    def progressive_tuning(self, criterion_spline='bic', criterion_rank='cv', trend_rank='centering',
                           core_init=None, u1_init=None, u2_init=None, u3_init=None,
                           share_init=False):
        """
        criterion_spline:
            to decide accept the next candidate eigenvector(s) or not.
            ['bic', 'loss']
        trend_rank:
            to decide the initial ranks and the search directions.
            ['centering', 'decreasing', 'increasing']
        share_init:
            decide the way we get initial tensor.
            share_init is only used in this function. see details in get_init()
        gradual_spline:
            True: we need to select eigenvector set from candidate_list.
            False: we directly use the eigenvector set specified by 'spline', would could be list/float/None.
        """

        start_time = time.time()

        self.criterion_spline = criterion_spline
        self.criterion_rank = criterion_rank
        self.trend_rank = trend_rank
        self.share_init = share_init

        ## if using _progressive_optimization(), then every time we optimize a parameter, we re-find the splines
        ## else, we use a fixed set of splines.
        if self.search_spline:
            self.opt_func = self._progressive_optimization  ## r1, r2, r3, lam, spline,
            spline_opt = []
        else:
            self.opt_func = self._gradient_optimization     ## r1, r2, r3, spline, lam,
            spline_opt = self.spline_list

        if self.trend_rank == 'centering':
            r1_opt, r2_opt, r3_opt = int(np.median(self.r1_list)), int(np.median(self.r2_list)), int(np.median(self.r3_list))
        if self.trend_rank == 'decreasing':
            r1_opt, r2_opt, r3_opt = self._find_max_valid_rank()
        if self.trend_rank == 'increasing':
            r1_opt, r2_opt, r3_opt = np.min(self.r1_list), np.min(self.r2_list), np.min(self.r3_list)

        ## change order of list
        self.r1_list.remove(r1_opt)
        self.r1_list.insert(0, r1_opt)
        self.r2_list.remove(r2_opt)
        self.r2_list.insert(0, r2_opt)
        self.r3_list.remove(r3_opt)
        self.r3_list.insert(0, r3_opt)

        lam_u1_opt = np.min(self.lam_u1_list)

        ## Init
        core_init, u1_init, u2_init, u3_init = self.get_init(r1_opt, r2_opt, r3_opt, share_init=self.share_init)
        if self.share_init and self.init_ is None:
            self._log('Initial run to set up the shared init model...')
            _, core_init, u1_init, u2_init, u3_init = \
                self.opt_func(r1=r1_opt, r2=r2_opt, r3=r3_opt, lam=lam_u1_opt,
                              core_init=core_init, u1_init=u1_init, u2_init=u2_init, u3_init=u3_init,
                              spline=spline_opt)
            self.save_init(core_init, u1_init, u2_init, u3_init)

        self._log('Start lam searching by loss/cv...')
        lam_u1_opt = self._search_lam(r1_opt, r2_opt, r3_opt, spline_opt, share_init=self.share_init)

        self._log('Start rank r1 searching ...')
        r1_post = self._search_r1(r2_opt, r3_opt, spline_opt, lam_u1_opt, share_init=self.share_init)

        self._log('Start rank r2 searching ...')
        r2_post = self._search_r2(r1_post, r3_opt, spline_opt, lam_u1_opt, share_init=self.share_init)

        self._log('Start rank r3 searching ...')
        r3_post = self._search_r3(r1_post, r2_post, spline_opt, lam_u1_opt, share_init=self.share_init)

        r1_opt, r2_opt, r3_opt = r1_post, r2_post, r3_post

        self._log('Finalizing ...')
        self.opt_func(r1=r1_opt, r2=r2_opt, r3=r3_opt, lam=lam_u1_opt, spline=spline_opt,
                      core_init=core_init, u1_init=u1_init, u2_init=u2_init, u3_init=u3_init, finalize=True)

        end_time = time.time()
        self.runtime = end_time - start_time
        if self.theta_true is not None:
            self._log(f'Final: runtime {self.runtime} bic {self.bic} mse {self.mse} rank {self.r1_opt, self.r2_opt, self.r3_opt} lam {lam_u1_opt} \n\t spline {self.spline_opt}')
        else:
            self._log(f'Final: runtime {self.runtime} bic {self.bic}                rank {self.r1_opt, self.r2_opt, self.r3_opt} lam {lam_u1_opt} \n\t spline {self.spline_opt}')

        return


class WeightClasses():
    def __init__(self, Z, A_vector, B, A_prob_tensor=None, methods=['equal'], truncation = 0.01):
        # Default gives equal weight.
        self.Z, self.A_vector, self.B = Z, A_vector, B
        self.N = self.Z.shape[0]
        self.w, self.w1 = {}, {}
        self.truncation = truncation

        if 'equal' in methods:
            self.compute_equal_weight()
        if 'entropy' in methods:
            self.compute_calibration_weight()
        if 'logit' in methods:
            self.compute_weight_by_logistic_regression()

        if A_prob_tensor is not None:
            self.compute_weight_from_true_prob(A_prob_tensor)

    def compute_equal_weight(self):
        self.w['equal'] = np.ones((self.N, self.B)) / self.N * 2
        self.w1['equal'] = np.ones((self.N, self.B)) / self.N * 2

    def compute_calibration_weight(self):
        """
        w_mat: the prob for treatment.
        w1_mat: the prob for observed (mix of treatment and outcome).
        """
        N, d = self.Z.shape

        Z_names = ['Z' + str(i) for i in range(d)]
        A_name = 'A'

        dat = pd.DataFrame(self.Z, columns=Z_names)

        w = np.zeros((self.N, self.B))
        w1 = np.zeros((self.N, self.B))
        for b in range(self.B):
            dat['A'] = self.A_vector == b
            _w, _w1, w0 = calibration_weight(dat, Z_names, A_name)
            w[:, b] = _w
            w1[:, b] = _w1
        self.w['entropy'], self.w1['entropy'] = w, w1
    def compute_weight_by_logistic_regression(self):
        from sklearn.linear_model import LogisticRegression
        lg = LogisticRegression()
        lg.fit(self.Z, self.A_vector)
        probs = lg.predict_proba(self.Z)

        w1_raw = 1.0 / np.clip(probs, self.truncation, 1-self.truncation)
        w0_raw = 1.0 / np.clip(1 - probs, self.truncation,1-self.truncation)

        w = np.zeros((self.N, self.B))
        for b in range(self.B):
            idx = self.A_vector == b
            w[idx, b] = w1_raw[idx, b]
            idx = self.A_vector != b
            w[idx, b] = w0_raw[idx, b]
            w[:, b]  = w[:, b] / sum(w[:, b]) * 2.0
        self.w['logit'] = w # scaled
        self.w1['logit'] = w1_raw  # unscaled

    def compute_weight_from_true_prob(self, A_prob_tensor):

        w1_raw = 1.0 / np.clip(A_prob_tensor[:, :, 0], self.truncation, 1-self.truncation)
        w0_raw = 1.0 / np.clip(1 - A_prob_tensor[:, :, 0], self.truncation, 1-self.truncation)

        w = np.zeros((self.N, self.B))
        for b in range(self.B):
            idx = self.A_vector == b
            w[idx, b] = w1_raw[idx, b]
            idx = self.A_vector != b
            w[idx, b] = w0_raw[idx, b]
            w[:, b] = w[:, b] / sum(w[:, b]) * 2.0
        self.w['true'] = w
        self.w1['true'] = w1_raw

    def get_w(self, method='equal'):
        return self.w[method]

    def get_w1(self, method='equal', R=None):
        if R is not None:
            w1 = self.w1[method]
            return w1[:, :, np.newaxis] * np.ones(R)
        return self.w1[method]


def get_integer_range(N, pct_low, pct_high):
    ## corner case?
    lower_bound = int(pct_low * N)
    upper_bound = int(pct_high * N)
    lower_bound = int(max(0, lower_bound))
    upper_bound = int(min(N, upper_bound))
    return list(range(lower_bound, upper_bound))


class SpatialPropensityScore():
    def __init__(self, Z, A_vector, B, V, truncation=.05):
        import statsmodels.api as sm
        self.N = Z.shape[0]
        self.B = B
        self.truncation = truncation

        X = pd.DataFrame(np.column_stack([Z, V]),
                         columns=['Z' + str(i) for i in np.arange(Z.shape[1])] +
                                 ['V' + str(i) for i in np.arange(V.shape[1])])

        selected_features = ['Z' + str(i) for i in np.arange(Z.shape[1])]
        remaining_features = ['V' + str(i) for i in np.arange(V.shape[1])]

        X_subset = sm.add_constant(X[selected_features])
        model = sm.MNLogit(A_vector + 1, X_subset).fit(disp=0)
        best_bic = np.log(X_subset.shape[0]) * len(model.params) - 2 * model.llf

        for feature in remaining_features:
            candidate_features = selected_features + [feature]
            X_subset = sm.add_constant(X[candidate_features])

            try:
                model = sm.MNLogit(A_vector + 1, X_subset).fit(disp=0)
                candidate_bic = np.log(X_subset.shape[0]) * len(model.params) - 2 * model.llf
                if candidate_bic < best_bic:
                    selected_features = candidate_features
            except LinAlgError:
                break

        self.selected_features = selected_features
        X_subset = sm.add_constant(X[selected_features])
        model = sm.MNLogit(A_vector, X_subset).fit(disp=0)
        probs = model.predict()

        w1_raw = 1.0 / np.clip(probs, self.truncation, 1-self.truncation)
        w0_raw = 1.0 / np.clip(1 - probs, self.truncation, 1-self.truncation)

        w = np.zeros((self.N, self.B))
        for b in range(self.B):
            idx = A_vector == b
            w[idx, b] = w1_raw[idx, b]
            idx = A_vector != b
            w[idx, b] = w0_raw[idx, b]
            w[:, b]  = w[:, b] / sum(w[:, b]) * 2.0
        self.w = w
        self.w1 = w1_raw

    def get_w(self):
        return self.w

    def get_w1(self, R=None):
        if R is not None:
            w1 = self.w1
            return w1[:, :, np.newaxis] * np.ones(R)
        return self.w1


def AIPW(theta_true, theta_hat, mask, Y_obs, A_vector, rho_NB):
    Y_obs = np.asarray(Y_obs)
    N, B, R = theta_hat.shape
    Y_hat = Y_tensor_to_Y_obs(theta_hat, A_vector)      # (N, R)

    if theta_true is not None:
        group_true = np.mean(theta_true, axis=0)        # (B, R)
        effect_true = group_true[1:, :] - group_true[[0], :]
    else:
        group_true = None
        effect_true = None

    group_hat = np.mean(theta_hat, axis=0)              # (B, R)
    effect_oi = group_hat[1:, :] - group_hat[[0], :]

    group_cw = np.zeros((B, R))                         # the first columns would be useless
    group_acw = np.zeros((B, R))                        # the first columns would be useless
    empirical_se = np.zeros((B, R))                     # the first columns would be useless

    for b in range(1, B):
        for r in range(R):
            control_idx = A_vector == 0                 # Control group where A_vector is 0
            treated_idx = A_vector == b                 # Treated group where A_vector == b
            combined_idx = treated_idx | control_idx    # Combined treated and control group
            nn = np.sum(combined_idx)

            if sum(treated_idx) == 0:
                group_cw[b, r] = np.nan
                group_acw[b, r] = np.nan
                empirical_se[b, r] = np.nan
            else:
                mu0_hat = theta_hat[combined_idx, 0, r]
                mu1_hat = theta_hat[combined_idx, b, r]

                ## Here cw for treated sums to 1, cw for controled sums to 1.
                cw = treated_idx[combined_idx] * rho_NB[combined_idx, b] + \
                     control_idx[combined_idx] * rho_NB[combined_idx, 0]

                cw_scaled = cw * nn

                A = np.where(A_vector[combined_idx] == b, 1, 0)
                Y = Y_obs[combined_idx, r]

                group_cw[b, r] = np.sum(Y * A * cw_scaled - Y * (1 - A) * cw_scaled)

                group_acw[b, r] = np.mean(mu1_hat - mu0_hat) + \
                                  np.mean(
                                      A * (Y - mu1_hat) * cw_scaled - \
                                      (1 - A) * (Y - mu0_hat) * cw_scaled
                                  )

                tau_treated = mu1_hat + (Y - mu1_hat) * A * cw_scaled
                tau_control = mu0_hat + (Y - mu0_hat) * (1 - A) * cw_scaled

                empirical_se[b, r] = np.std(tau_treated - tau_control, ddof=0) / np.sqrt(nn)

    effect_cw = group_cw[1:, :]
    effect_acw = group_acw[1:, :]
    empirical_se = empirical_se[1:, :]

    empirical_lower = effect_acw - 1.96 * empirical_se
    empirical_upper = effect_acw + 1.96 * empirical_se

    if effect_true is not None:
        coverage = ((empirical_lower <= effect_true) & (effect_true <= empirical_upper)) * 1
        bias_oi = effect_oi - effect_true
        bias_cw = effect_cw - effect_true
        bias_acw = effect_acw - effect_true
    else:
        coverage = None
        bias_oi = None
        bias_cw = None
        bias_acw = None

    stats = {
        ## all size of (B-1) x R
        'effect_true': effect_true,
        'effect_oi': effect_oi,
        'effect_cw': effect_cw,
        'effect_acw': effect_acw,
        'bias_oi': bias_oi,
        'bias_cw': bias_cw,
        'bias_acw': bias_acw,
        'acw_se': empirical_se,
        'acw_lower': empirical_lower,
        'acw_upper': empirical_upper,
        'acw_coverage': coverage
    }

    return stats


