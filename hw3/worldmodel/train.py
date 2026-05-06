import argparse
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from dataset import make_datasets, make_eval_dataset_from_dataset_id
from model import TrmWorldModel


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, device):
    is_train = optimizer is not None
    model.train(is_train)
    criterion = nn.MSELoss()
    total_loss = 0.0
    total_count = 0

    for batch in loader:
        state = batch["state"].to(device)
        action = batch["action"].to(device)
        target = batch["target"].to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        pred = model(state, action)
        loss = criterion(pred, target)

        if is_train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * target.numel()
        total_count += target.numel()

    return total_loss / max(total_count, 1)


@torch.no_grad()
def evaluate_rollout(
    model,
    eval_ds,
    device,
    num_rollout_episodes: int = 3,
    rollout_max_steps: int = 0,
    save_rollout_dir: str = "",
):
    model.eval()

    rollout_sq_err_sum = 0.0
    rollout_elem_count = 0
    one_step_sq_err_sum = 0.0
    one_step_elem_count = 0
    episode_count = min(num_rollout_episodes, eval_ds.num_episodes())

    save_dir = Path(save_rollout_dir) if save_rollout_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    state_mean = eval_ds.stats.state_mean.to(device)
    state_std = eval_ds.stats.state_std.to(device)
    action_mean = eval_ds.stats.action_mean.to(device)
    action_std = eval_ds.stats.action_std.to(device)

    def normalize_state(x):
        return (x - state_mean) / state_std

    def denormalize_state(x):
        return x * state_std + state_mean

    def normalize_action(x):
        return (x - action_mean) / action_std

    for episode_idx in range(episode_count):
        episode = eval_ds.get_episode(episode_idx, normalize=False)
        states_raw = episode["state"].to(device)
        actions_raw = episode["action"].to(device)
        targets_raw = episode["target"].to(device)

        states = normalize_state(states_raw)
        actions = normalize_action(actions_raw)

        total_steps = actions.shape[0]
        steps = total_steps if rollout_max_steps <= 0 else min(rollout_max_steps, total_steps)

        pred_rollout = torch.zeros((steps + 1, states.shape[-1]), device=device)
        gt_rollout = torch.zeros((steps + 1, states.shape[-1]), device=device)

        pred_rollout[0] = states[0]
        gt_rollout[0] = states[0]

        for t in range(steps):
            pred_prefix = pred_rollout[: t + 1].unsqueeze(0)
            action_prefix = actions[: t + 1].unsqueeze(0)
            pred_next = model(pred_prefix, action_prefix)[0, -1]
            pred_rollout[t + 1] = pred_next
            gt_rollout[t + 1] = normalize_state(targets_raw[t])

        pred_rollout_raw = denormalize_state(pred_rollout)
        gt_rollout_raw = denormalize_state(gt_rollout)

        rollout_sq_err = (pred_rollout[1:] - gt_rollout[1:]) ** 2
        rollout_sq_err_sum += rollout_sq_err.sum().item()
        rollout_elem_count += rollout_sq_err.numel()

        tf_pred = model(states[:steps].unsqueeze(0), actions[:steps].unsqueeze(0))[0]
        one_step_target = normalize_state(targets_raw[:steps])
        one_step_sq_err = (tf_pred - one_step_target) ** 2
        one_step_sq_err_sum += one_step_sq_err.sum().item()
        one_step_elem_count += one_step_sq_err.numel()

        if save_dir is not None:
            np.savez_compressed(
                save_dir / f"rollout_episode_{episode_idx:03d}.npz",
                pred_states=pred_rollout_raw.detach().cpu().numpy(),
                gt_states=gt_rollout_raw.detach().cpu().numpy(),
                actions=actions_raw[:steps].detach().cpu().numpy(),
            )

    return {
        "rollout_mse": rollout_sq_err_sum / max(rollout_elem_count, 1),
        "one_step_mse": one_step_sq_err_sum / max(one_step_elem_count, 1),
        "num_eval_episodes": episode_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", type=str, default="D4RL/door/expert-v2")
    parser.add_argument("--seq_len", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=1)
    parser.add_argument("--max_train_episodes", type=int, default=100)
    parser.add_argument("--max_val_episodes", type=int, default=20)
    parser.add_argument("--max_test_episodes", type=int, default=20)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--best_ckpt_name", type=str, default="best_val_model.pt")
    parser.add_argument("--do_rollout", "--do-rollout", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_rollout_episodes", type=int, default=10)
    parser.add_argument("--rollout_max_steps", type=int, default=16)
    parser.add_argument("--save_rollout_dir", type=str, default="")
    parser.add_argument("--extra_test_dataset_id", type=str, default="D4RL/door/cloned-v2")
    parser.add_argument("--extra_test_episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, test_ds = make_datasets(
        args.dataset_id,
        seq_len=args.seq_len,
        max_train_episodes=args.max_train_episodes,
        max_val_episodes=args.max_val_episodes,
        max_test_episodes=args.max_test_episodes,
    )

    first_batch = train_ds[0]
    state_dim = first_batch["state"].shape[-1]
    action_dim = first_batch["action"].shape[-1]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = TrmWorldModel(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = save_dir / args.best_ckpt_name

    best_val = float("inf")
    history = {"epoch": [], "train_mse": [], "val_mse": [], "test_mse": []}
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device)
        with torch.no_grad():
            val_loss = run_epoch(model, val_loader, optimizer=None, device=device)
            epoch_test_loss = run_epoch(model, test_loader, optimizer=None, device=device)

        history["epoch"].append(epoch)
        history["train_mse"].append(train_loss)
        history["val_mse"].append(val_loss)
        history["test_mse"].append(epoch_test_loss)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(args),
                },
                best_ckpt_path,
            )

        print(
            f"Epoch {epoch:03d} | train_mse={train_loss:.6f} | "
            f"val_mse={val_loss:.6f} | test_mse={epoch_test_loss:.6f}"
        )

    print(f"Best val_mse={best_val:.6f} | saved to {best_ckpt_path}")
    history_path = save_dir / "loss_history.npz"
    np.savez_compressed(history_path, **{k: np.asarray(v) for k, v in history.items()})
    print(f"Saved loss history to {history_path}")

    checkpoint = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    with torch.no_grad():
        test_mse = run_epoch(model, test_loader, optimizer=None, device=device)
    print(f"Best/Test | test_mse={test_mse:.6f}")

    extra_eval_ds = make_eval_dataset_from_dataset_id(
        args.extra_test_dataset_id,
        seq_len=args.seq_len,
        stats=train_ds.stats,
        max_episodes=args.extra_test_episodes,
    )
    extra_eval_subset = Subset(extra_eval_ds, list(range(min(20, len(extra_eval_ds)))))
    extra_eval_loader = DataLoader(extra_eval_subset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        extra_mse = run_epoch(model, extra_eval_loader, optimizer=None, device=device)
    print(f"Extra/Test | dataset={args.extra_test_dataset_id} | mse={extra_mse:.6f}")

    # rollout
    if args.do_rollout:
        rollout_metrics = evaluate_rollout(
            model,
            test_ds,
            device,
            num_rollout_episodes=args.num_rollout_episodes,
            rollout_max_steps=args.rollout_max_steps,
            save_rollout_dir=args.save_rollout_dir,
        )
        print(
            f"Rollout/Test | rollout_mse={rollout_metrics['rollout_mse']:.6f} | "
            f"one_step_mse={rollout_metrics['one_step_mse']:.6f}"
        )


if __name__ == "__main__":
    main()
