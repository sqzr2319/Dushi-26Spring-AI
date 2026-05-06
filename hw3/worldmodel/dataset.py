from dataclasses import dataclass
from typing import List, Tuple

import minari
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class NormalizationStats:
    state_mean: torch.Tensor
    state_std: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor


def _to_state_array(observations) -> np.ndarray:
    if isinstance(observations, dict):
        if "observation" in observations:
            arr = np.asarray(observations["observation"])
        elif "state" in observations:
            arr = np.asarray(observations["state"])
        else:
            first_key = list(observations.keys())[0]
            arr = np.asarray(observations[first_key])
    else:
        arr = np.asarray(observations)
    return arr.astype(np.float32)


class TransitionSequenceDataset(Dataset):
    def __init__(
        self,
        state_seqs: List[np.ndarray],
        action_seqs: List[np.ndarray],
        target_seqs: List[np.ndarray],
        seq_len: int,
        stats: NormalizationStats,
        random_crop: bool = False,
    ):
        if len(state_seqs) != len(action_seqs) or len(state_seqs) != len(target_seqs):
            raise ValueError("state/action/target episode 数量不一致")

        self.state_seqs = state_seqs
        self.action_seqs = action_seqs
        self.target_seqs = target_seqs
        self.seq_len = seq_len
        self.stats = stats
        self.random_crop = random_crop

        self.indices: List[Tuple[int, int]] = []
        if not self.random_crop:
            for episode_idx, x_state in enumerate(self.state_seqs):
                max_start = len(x_state) - self.seq_len
                if max_start < 0:
                    continue
                for start in range(max_start + 1):
                    self.indices.append((episode_idx, start))

    def __len__(self):
        if self.random_crop:
            return len(self.state_seqs)
        return len(self.indices)

    def num_episodes(self) -> int:
        return len(self.state_seqs)

    def get_episode(self, episode_idx: int, normalize: bool = True):
        states = self.state_seqs[episode_idx]
        actions = self.action_seqs[episode_idx]
        next_states = self.target_seqs[episode_idx]

        if normalize:
            states = (states - self.stats.state_mean.numpy()) / self.stats.state_std.numpy()
            actions = (actions - self.stats.action_mean.numpy()) / self.stats.action_std.numpy()
            next_states = (next_states - self.stats.state_mean.numpy()) / self.stats.state_std.numpy()

        return {
            "state": torch.from_numpy(states),
            "action": torch.from_numpy(actions),
            "target": torch.from_numpy(next_states),
        }

    def __getitem__(self, idx: int):
        if self.random_crop:
            episode_idx = int(np.random.randint(0, len(self.state_seqs)))
            max_start = len(self.state_seqs[episode_idx]) - self.seq_len
            if max_start < 0:
                raise ValueError("episode长度不足以采样seq_len")
            start = int(np.random.randint(0, max_start + 1))
        else:
            episode_idx, start = self.indices[idx]
        x_state = self.state_seqs[episode_idx][start : start + self.seq_len]
        x_action = self.action_seqs[episode_idx][start : start + self.seq_len]
        y_next_state = self.target_seqs[episode_idx][start : start + self.seq_len]

        x_state = (x_state - self.stats.state_mean.numpy()) / self.stats.state_std.numpy()
        x_action = (x_action - self.stats.action_mean.numpy()) / self.stats.action_std.numpy()
        y_next_state = (y_next_state - self.stats.state_mean.numpy()) / self.stats.state_std.numpy()

        return {
            "state": torch.from_numpy(x_state),
            "action": torch.from_numpy(x_action),
            "target": torch.from_numpy(y_next_state),
        }

def _episodes_to_triples(episodes, seq_len: int):
    state_seqs: List[np.ndarray] = []
    action_seqs: List[np.ndarray] = []
    target_seqs: List[np.ndarray] = []

    for ep in episodes:
        obs = _to_state_array(ep.observations)
        act = np.asarray(ep.actions, dtype=np.float32)
        if obs.ndim > 2:
            obs = obs.reshape(obs.shape[0], -1)
        if act.ndim > 2:
            act = act.reshape(act.shape[0], -1)
        if len(obs) != len(act) + 1:
            continue
        x_state = obs[:-1]
        y_next = obs[1:]
        if len(x_state) < seq_len:
            continue
        state_seqs.append(x_state)
        action_seqs.append(act)
        target_seqs.append(y_next)

    return state_seqs, action_seqs, target_seqs


def make_eval_dataset_from_dataset_id(
    dataset_id: str,
    seq_len: int,
    stats: NormalizationStats,
    max_episodes: int = 10,
):
    dataset = minari.load_dataset(dataset_id, download=True)
    episodes = list(dataset.iterate_episodes())[:max_episodes]

    state_seqs, action_seqs, target_seqs = _episodes_to_triples(episodes, seq_len)
    if len(state_seqs) == 0:
        raise ValueError(f"评估集为空：{dataset_id}，请检查max_episodes或seq_len")

    return TransitionSequenceDataset(
        state_seqs,
        action_seqs,
        target_seqs,
        seq_len=seq_len,
        stats=stats,
        random_crop=False,
    )


def make_datasets(
    dataset_id: str,
    seq_len: int = 32,
    max_train_episodes: int = 100,
    max_val_episodes: int = 20,
    max_test_episodes: int = 20,
):
    dataset = minari.load_dataset(dataset_id, download=True)
    episodes = list(dataset.iterate_episodes())

    if len(episodes) < 3:
        raise ValueError("数据集episode数量过少，无法按7:2:1划分")

    train_end = int(len(episodes) * 0.7)
    val_end = int(len(episodes) * 0.9)
    train_end = min(max(train_end, 1), len(episodes) - 2)
    val_end = min(max(val_end, train_end + 1), len(episodes) - 1)

    train_eps = episodes[:train_end][:max_train_episodes]
    val_eps = episodes[train_end:val_end][:max_val_episodes]
    test_eps = episodes[val_end:][:max_test_episodes]

    train_state_seqs, train_action_seqs, train_target_seqs = _episodes_to_triples(train_eps, seq_len)
    val_state_seqs, val_action_seqs, val_target_seqs = _episodes_to_triples(val_eps, seq_len)
    test_state_seqs, test_action_seqs, test_target_seqs = _episodes_to_triples(test_eps, seq_len)

    if len(train_state_seqs) == 0:
        raise ValueError("训练集为空，请增大 max_train_episodes 或减小 seq_len")
    if len(val_state_seqs) == 0:
        raise ValueError("验证集为空，请增大 max_val_episodes 或减小 seq_len")
    if len(test_state_seqs) == 0:
        raise ValueError("测试集为空，请增大 max_test_episodes 或减小 seq_len")

    train_states_concat = np.concatenate(train_state_seqs, axis=0)
    train_actions_concat = np.concatenate(train_action_seqs, axis=0)

    eps = 1e-6
    stats = NormalizationStats(
        state_mean=torch.from_numpy(train_states_concat.mean(axis=0)),
        state_std=torch.from_numpy(train_states_concat.std(axis=0) + eps),
        action_mean=torch.from_numpy(train_actions_concat.mean(axis=0)),
        action_std=torch.from_numpy(train_actions_concat.std(axis=0) + eps),
    )

    train_ds = TransitionSequenceDataset(
        train_state_seqs,
        train_action_seqs,
        train_target_seqs,
        seq_len=seq_len,
        stats=stats,
        random_crop=False,
    )
    val_ds = TransitionSequenceDataset(
        val_state_seqs,
        val_action_seqs,
        val_target_seqs,
        seq_len=seq_len,
        stats=stats,
        random_crop=False,
    )
    test_ds = TransitionSequenceDataset(
        test_state_seqs,
        test_action_seqs,
        test_target_seqs,
        seq_len=seq_len,
        stats=stats,
        random_crop=False,
    )
    return train_ds, val_ds, test_ds
