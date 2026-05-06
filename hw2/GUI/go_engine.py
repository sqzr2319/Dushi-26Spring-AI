from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List, Optional, Tuple

import numpy as np

BLACK = 1
WHITE = -1
EMPTY = 0


@dataclass
class MoveResult:
    done: bool
    winner: int
    black_score: float
    white_score: float
    reward: float


def _import_code2_gogame():
    repo_root = Path(__file__).resolve().parents[2]
    code2_dir = repo_root / "hw2" / "code2"
    if str(code2_dir) not in sys.path:
        sys.path.insert(0, str(code2_dir))
    from env import GoGame

    if GoGame is None:
        raise RuntimeError(
            "Failed to import env.GoGame from hw2/code2. "
            "Please ensure the code2 Go environment is available."
        )
    return GoGame


class GoEngine:
    """Adapter over `code2/env/go/go_env.py::GoGame` for GUI usage."""

    def __init__(self, n: int = 7, komi: float = 0.0) -> None:
        if n <= 1:
            raise ValueError("Board size n must be > 1")
        self.n = int(n)
        self.komi = float(komi)
        self.pass_action = self.n * self.n

        GoGame = _import_code2_gogame()
        self._game = GoGame(n=self.n, obs_mode="extra_feature")

        self.board = np.zeros((self.n, self.n), dtype=np.int8)
        self.current_player = BLACK
        self.ended = False
        self.winner = EMPTY
        self.reward = 0.0
        self.move_count = 0
        self.pass_count = 0
        self.last_move: Optional[Tuple[int, int]] = None
        self.ko_point: Optional[Tuple[int, int]] = None
        self.reset()

    def reset(self) -> None:
        self._game.reset()
        self.winner = EMPTY
        self.reward = 0.0
        self.move_count = 0
        self.pass_count = 0
        self.last_move = None
        self.ko_point = None
        self._sync_state()

    def clone(self) -> "GoEngine":
        new_engine = GoEngine(self.n, self.komi)
        new_engine._game = self._game.fork()
        new_engine.winner = self.winner
        new_engine.reward = self.reward
        new_engine.move_count = self.move_count
        new_engine.pass_count = self.pass_count
        new_engine.last_move = self.last_move
        new_engine.ko_point = self.ko_point
        new_engine._sync_state()
        return new_engine

    def action_to_coord(self, action: int) -> Optional[Tuple[int, int]]:
        if action == self.pass_action:
            return None
        if action < 0 or action >= self.pass_action:
            raise ValueError(f"Invalid action={action}")
        return divmod(action, self.n)

    def coord_to_action(self, x: int, y: int) -> int:
        if not (0 <= x < self.n and 0 <= y < self.n):
            raise ValueError(f"Out of range coord=({x},{y})")
        return x * self.n + y

    def _sync_state(self) -> None:
        self.board = self._game.board_array.astype(np.int8, copy=True)
        self.current_player = int(self._game.current_player)
        self.ended = bool(self._game.ended)

    def is_legal_action(self, action: int, color: Optional[int] = None) -> bool:
        if self.ended:
            return False
        if action == self.pass_action:
            return True
        if action < 0 or action >= self.pass_action:
            return False

        if color is None or int(color) == int(self.current_player):
            mask = np.asarray(self._game.action_mask)
            return bool(mask[action] > 0)

        coord = self.action_to_coord(action)
        legal_coords = self._game.board.get_legal_moves(int(color))
        return coord in legal_coords

    def legal_actions(self) -> List[int]:
        if self.ended:
            return []
        mask = np.asarray(self._game.action_mask)
        actions = np.nonzero(mask[:-1] > 0)[0].astype(np.int32).tolist()
        actions.append(self.pass_action)
        return [int(a) for a in actions]

    def get_action_mask(self) -> np.ndarray:
        if self.ended:
            return np.zeros(self.pass_action + 1, dtype=np.float64)
        return np.asarray(self._game.action_mask, dtype=np.float64).copy()

    def _has_non_pass_legal(self, color: int) -> bool:
        legal_coords = self._game.board.get_legal_moves(int(color))
        return len(legal_coords) > 0

    def play_action(self, action: int) -> MoveResult:
        if self.ended:
            raise ValueError("Game has ended, please reset.")
        if not self.is_legal_action(action):
            raise ValueError("Illegal move")

        mover = self.current_player
        self.move_count += 1
        if action == self.pass_action:
            self.pass_count += 1
            self.last_move = None
        else:
            self.pass_count = 0
            coord = self.action_to_coord(action)
            self.last_move = (int(coord[0]), int(coord[1]))
        self.ko_point = None

        try:
            _, _, done = self._game.step(int(action), return_obs=False)
        except Exception as ex:
            raise ValueError(str(ex))

        self._sync_state()

        # Extra GUI condition: if the next player has no non-pass move,
        # end the game immediately using code2 board scoring.
        if not done and not self._has_non_pass_legal(self.current_player):
            done = True
            self._game._ended = True
            self._sync_state()

        black_score, white_score = self.compute_score()
        if done:
            if black_score > white_score:
                self.winner = BLACK
            elif white_score > black_score:
                self.winner = WHITE
            else:
                self.winner = EMPTY

            if self.winner == EMPTY:
                self.reward = 0.0
            elif self.winner == mover:
                self.reward = 1.0
            else:
                self.reward = -1.0

            return MoveResult(True, self.winner, black_score, white_score, self.reward)

        self.winner = EMPTY
        self.reward = 0.0
        return MoveResult(False, EMPTY, black_score, white_score, 0.0)

    def compute_score(self) -> Tuple[float, float]:
        black_score, white_score = self._game.board.get_score()
        return float(black_score), float(white_score + self.komi)

    def get_observation_extra_feature(self) -> np.ndarray:
        return np.asarray(self._game.observation, dtype=np.float64)

    def compute_canonical_form_obs(self, obs: np.ndarray, player: int) -> np.ndarray:
        return np.asarray(self._game.compute_canonical_form_obs(obs, player), dtype=np.float64)

    def get_canonical_observation(self) -> np.ndarray:
        return np.asarray(self._game.get_canonical_form_obs(), dtype=np.float64)
