from __future__ import annotations

import numpy as np


def _to_numpy_2d(X) -> np.ndarray:
    """Convert input batch to a 2D numpy array."""
    if hasattr(X, "detach"):
        X = X.detach().cpu().numpy()
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    return X


def identity_base_function(X) -> np.ndarray:
    """Identity basis: keep original features."""
    return _to_numpy_2d(X)


def go_extra_feature_basis(X) -> np.ndarray:
    """Nonlinear basis map Phi(X) for Go extra features.

    Input layout:
      [board, liberty, self_neighbor, opp_neighbor, player, action_mask]

    We keep the original features and append nonlinear transforms on X:
      1) polynomial terms (square and interactions),
      2) local RBF responses on a tactical score.
    """
    X = _to_numpy_2d(X)
    dim = X.shape[1]

    # Go extra_feature: dim = 4*(n*n) + 1 + (n*n+1) = 5*(n*n) + 2.
    board_size = (dim - 2) // 5
    if board_size <= 0 or board_size * 5 + 2 != dim:
        # Safe fallback for non-extra-feature inputs.
        return np.concatenate([X, X * X, X * X * X], axis=1)

    board = X[:, :board_size]
    liberty = X[:, board_size: 2 * board_size]
    neigh_self = X[:, 2 * board_size: 3 * board_size]
    neigh_opp = X[:, 3 * board_size: 4 * board_size]
    player = X[:, 4 * board_size: 4 * board_size + 1]
    action_mask = X[:, 4 * board_size + 1:]

    pressure = neigh_self - neigh_opp
    local_score = np.clip(0.6 * liberty + 0.4 * pressure, -1.0, 1.0)

    board_sq = board * board
    liberty_sq = liberty * liberty
    pressure_sq = pressure * pressure

    interaction_board_lib = board * liberty
    interaction_board_pressure = board * pressure
    interaction_lib_pressure = liberty * pressure

    action_mask_board = action_mask[:, :board_size]
    valid_local_score = action_mask_board * local_score
    valid_pressure = action_mask_board * pressure

    # Radial basis responses on local tactical score.
    sigma = 0.30
    denom = 2.0 * sigma * sigma
    centers = (-0.75, -0.25, 0.25, 0.75)
    rbf_local = np.concatenate(
        [np.exp(-((local_score - c) ** 2) / denom) for c in centers],
        axis=1,
    )

    occupancy_ratio = np.mean(np.abs(board), axis=1, keepdims=True)
    stone_balance = np.mean(board, axis=1, keepdims=True)
    liberty_mean = np.mean(liberty, axis=1, keepdims=True)
    pressure_mean = np.mean(pressure, axis=1, keepdims=True)
    legal_ratio = np.mean(action_mask, axis=1, keepdims=True)
    local_score_mean = np.mean(local_score, axis=1, keepdims=True)
    local_score_std = np.std(local_score, axis=1, keepdims=True)
    attack_signal = np.mean((board > 0).astype(np.float64) * local_score, axis=1, keepdims=True)
    defense_signal = np.mean((board < 0).astype(np.float64) * (-local_score), axis=1, keepdims=True)

    return np.concatenate(
        [
            # Original X
            board,
            liberty,
            neigh_self,
            neigh_opp,
            player,
            action_mask,

            # Polynomial / interaction terms
            board_sq,
            liberty_sq,
            pressure_sq,
            interaction_board_lib,
            interaction_board_pressure,
            interaction_lib_pressure,
            local_score,

            # RBF terms
            rbf_local,

            # Action-aware local features
            valid_local_score,
            valid_pressure,

            # Global summary terms
            occupancy_ratio,
            stone_balance,
            liberty_mean,
            pressure_mean,
            legal_ratio,
            local_score_mean,
            local_score_std,
            attack_signal,
            defense_signal,
        ],
        axis=1,
    )
