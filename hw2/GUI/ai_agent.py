from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from go_engine import GoEngine


class CheckpointPolicyAI:
    """Load a PyTorch policy/value checkpoint and select legal moves."""

    def __init__(
        self,
        checkpoint_path: Path,
        board_size: int = 7,
        use_basis: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.board_size = board_size
        self.use_basis = use_basis
        self.ready = False
        self.error_message: Optional[str] = None
        self.model = None
        self.trainer = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            repo_root = Path(__file__).resolve().parents[2]
            net_path = repo_root / "hw3" / "alphazero" / "model" / "example_net.py"
            spec = importlib.util.spec_from_file_location("hw3_example_net_for_gui", net_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load network definition from {net_path}")
            example_net = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(example_net)
            BaseNetConfig = example_net.BaseNetConfig
            MyNet = example_net.MyNet

            if not self.checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

            n = self.board_size
            action_size = n * n + 1
            model = MyNet(
                (n, n),
                action_size,
                BaseNetConfig(num_channels=32, linear_hidden=[128, 128]),
                device="cpu",
            )
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()

            self.model = model
            self.trainer = model
            self.ready = True
            self.error_message = None
        except Exception as ex:
            self.ready = False
            self.error_message = str(ex)

    def choose_action(self, engine: GoEngine) -> Tuple[int, float]:
        legal = engine.legal_actions()
        if not legal:
            return engine.pass_action, 0.0

        if not self.ready or self.trainer is None:
            return int(np.random.choice(legal)), 0.0

        canonical_obs = (engine.board.astype(np.float32) * float(engine.current_player))
        observation = torch.from_numpy(canonical_obs).unsqueeze(0)
        with torch.no_grad():
            log_pi, v = self.trainer(observation)
        pi = torch.exp(log_pi).cpu().numpy()[0]
        v = v.cpu().numpy()[0]

        pi = np.asarray(pi, dtype=np.float64)
        mask = engine.get_action_mask().astype(np.float64)

        # UX guard: avoid early-game immediate PASS, but still allow PASS to
        # finish games (e.g., after opponent PASS or in late game).
        non_pass_legal = [a for a in legal if a != engine.pass_action]
        empty_points = int(np.sum(engine.board == 0))
        prefer_board_move = (engine.pass_count == 0) and (empty_points > max(6, engine.n))
        if non_pass_legal and prefer_board_move:
            mask[engine.pass_action] = 0.0

        scores = pi * mask

        if np.sum(scores) <= 0:
            return int(np.random.choice(legal)), float(np.asarray(v).reshape(-1)[0])

        action = int(np.argmax(scores))
        if not engine.is_legal_action(action):
            # Fallback: choose best legal move by masked policy ranking.
            order = np.argsort(-scores)
            for a in order:
                aa = int(a)
                if engine.is_legal_action(aa):
                    action = aa
                    break
            else:
                action = int(np.random.choice(legal))

        return action, float(np.asarray(v).reshape(-1)[0])
