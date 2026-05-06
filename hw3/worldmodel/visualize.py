import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def parse_args():
    parser = argparse.ArgumentParser(description="Pretty visualization for Door observation trajectories.")
    parser.add_argument("--dataset_id", type=str, default="D4RL/door/expert-v2")
    parser.add_argument("--episode_idx", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--obs_path", type=str, default="", help="Optional .npy file path for obs trajectory [T,39]")
    parser.add_argument("--rollout_npz", type=str, default="", help="Optional rollout .npz with pred_states/gt_states")
    parser.add_argument("--rollout_dir", type=str, default="", help="Optional directory of rollout_episode_*.npz files")
    parser.add_argument("--output_dir", type=str, default="vis_outputs")
    parser.add_argument("--gif_name", type=str, default="door_obs_animation.gif")
    parser.add_argument("--png_name", type=str, default="door_obs_dashboard.png")
    parser.add_argument("--comparison_name", type=str, default="rollout_state_comparison.png")
    parser.add_argument("--error_name", type=str, default="rollout_error_accumulation.png")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--no_show", action="store_true")
    return parser.parse_args()


def setup_style():
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "text.color": "#111111",
            "grid.color": "#D0D0D0",
            "font.size": 11,
            "axes.titleweight": "bold",
        }
    )


def load_observation_trajectory(dataset_id: str, episode_idx: int, max_steps: int, obs_path: str):
    if obs_path:
        obs_seq = np.load(obs_path).astype(np.float32)
        if obs_seq.ndim != 2 or obs_seq.shape[1] != 39:
            raise ValueError(f"obs_path应为[T,39]，当前是{obs_seq.shape}")
        return obs_seq[:max_steps]

    import minari

    dataset = minari.load_dataset(dataset_id)
    episodes = list(dataset.iterate_episodes())
    if episode_idx >= len(episodes):
        raise ValueError(f"episode_idx={episode_idx}超出范围，数据集只有{len(episodes)}条")
    obs_seq = np.asarray(episodes[episode_idx].observations, dtype=np.float32)
    return obs_seq[:max_steps]


def smooth_curve(x: np.ndarray, window: int = 7):
    if len(x) < window:
        return x
    kernel = np.ones(window, dtype=np.float32) / window
    return np.convolve(x, kernel, mode="same")


def build_dashboard(obs_seq: np.ndarray, save_path: Path):
    latch = obs_seq[:, 27]
    door_hinge = obs_seq[:, 28]
    palm_pos = obs_seq[:, 29:32]
    handle_pos = obs_seq[:, 32:35]
    rel_pos = obs_seq[:, 35:38]
    door_open_flag = obs_seq[:, 38]
    dist = np.linalg.norm(rel_pos, axis=1)

    t = np.arange(len(obs_seq))
    hinge_s = smooth_curve(door_hinge)
    latch_s = smooth_curve(latch)
    dist_s = smooth_curve(dist)

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.0, 1.0], hspace=0.28, wspace=0.2)

    ax_main = fig.add_subplot(gs[0, :])
    ax_dist = fig.add_subplot(gs[1, 0])
    ax_open = fig.add_subplot(gs[1, 1])
    ax_xz = fig.add_subplot(gs[2, 0])
    ax_card = fig.add_subplot(gs[2, 1])

    ax_main.plot(t, door_hinge, color="#56CCF2", alpha=0.25, linewidth=1.5)
    ax_main.plot(t, hinge_s, color="#56CCF2", linewidth=2.6, label="Door hinge (smoothed)")
    ax_main.plot(t, latch_s, color="#F2994A", linewidth=2.2, label="Latch (smoothed)")
    ax_main.set_title("Door Dynamics Timeline", fontsize=14)
    ax_main.set_ylabel("Value")
    ax_main.legend(loc="upper left", frameon=True)

    ax_dist.plot(t, dist, color="#27AE60", alpha=0.3)
    ax_dist.plot(t, dist_s, color="#2ECC71", linewidth=2.4)
    ax_dist.fill_between(t, 0, dist_s, color="#2ECC71", alpha=0.12)
    ax_dist.set_title("Palm-Handle Distance")
    ax_dist.set_xlabel("Step")
    ax_dist.set_ylabel("L2 Distance")

    ax_open.step(t, door_open_flag, where="mid", color="#EB5757", linewidth=2.2)
    ax_open.set_title("Door Open Flag")
    ax_open.set_xlabel("Step")
    ax_open.set_ylim(-1.2, 1.2)

    ax_xz.plot(handle_pos[:, 0], handle_pos[:, 2], color="#9B51E0", linewidth=2.5, label="Handle")
    for i in range(1, len(palm_pos)):
        alpha = i / len(palm_pos)
        ax_xz.plot(
            palm_pos[i - 1 : i + 1, 0],
            palm_pos[i - 1 : i + 1, 2],
            color="#56CCF2",
            alpha=0.12 + 0.88 * alpha,
            linewidth=2.0,
        )
    ax_xz.scatter(palm_pos[0, 0], palm_pos[0, 2], c="#56CCF2", s=80, marker="o", label="Palm Start")
    ax_xz.scatter(palm_pos[-1, 0], palm_pos[-1, 2], c="#2D9CDB", s=90, marker="*", label="Palm End")
    ax_xz.set_title("Palm vs Handle Trajectory (x-z)")
    ax_xz.set_xlabel("x")
    ax_xz.set_ylabel("z")
    ax_xz.axis("equal")
    ax_xz.legend(loc="best", frameon=True)

    ax_card.axis("off")
    summary = (
        "Trajectory Summary\n\n"
        f"Steps: {len(obs_seq)}\n"
        f"Door hinge max: {door_hinge.max():.3f}\n"
        f"Door hinge final: {door_hinge[-1]:.3f}\n"
        f"Min palm-handle dist: {dist.min():.3f}\n"
        f"Mean palm-handle dist: {dist.mean():.3f}\n"
        f"Open ratio: {(door_open_flag > 0).mean() * 100:.1f}%"
    )
    ax_card.text(
        0.05,
        0.95,
        summary,
        va="top",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#1E2630", edgecolor="#3A495A", alpha=0.95),
    )

    fig.suptitle("Door Observation Dashboard", fontsize=18, y=0.98, weight="bold")
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig, {
        "latch": latch,
        "door_hinge": door_hinge,
        "palm_pos": palm_pos,
        "handle_pos": handle_pos,
        "dist": dist,
        "door_open_flag": door_open_flag,
    }


def build_animation(metrics: dict, save_path: Path, fps: int):
    palm_pos = metrics["palm_pos"]
    handle_pos = metrics["handle_pos"]
    door_hinge = metrics["door_hinge"]
    latch = metrics["latch"]
    dist = metrics["dist"]
    door_open_flag = metrics["door_open_flag"]
    T = len(door_hinge)

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor("#101419")
    ax.set_facecolor("#151B22")
    ax.set_title("Door Interaction Animation (x-z)", fontsize=14)
    ax.set_xlabel("x")
    ax.set_ylabel("z")

    all_x = np.concatenate([palm_pos[:, 0], handle_pos[:, 0]])
    all_z = np.concatenate([palm_pos[:, 2], handle_pos[:, 2]])
    margin = 0.05
    ax.set_xlim(all_x.min() - margin, all_x.max() + margin)
    ax.set_ylim(all_z.min() - margin, all_z.max() + margin)

    handle_line, = ax.plot(handle_pos[:, 0], handle_pos[:, 2], color="#9B51E0", linewidth=2.5, label="Handle")
    palm_trace, = ax.plot([], [], color="#56CCF2", linewidth=2.0, alpha=0.9, label="Palm Trace")
    palm_point, = ax.plot([], [], "o", color="#56CCF2", markersize=8, label="Palm")
    handle_point, = ax.plot([], [], "x", color="#BB6BD9", markersize=8)
    link_line, = ax.plot([], [], "-", color="#2D9CDB", linewidth=1.8, alpha=0.8)

    text_box = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#1E2630", edgecolor="#3A495A", alpha=0.95),
    )
    ax.legend(loc="lower right", frameon=True)

    def init():
        palm_trace.set_data([], [])
        palm_point.set_data([], [])
        handle_point.set_data([], [])
        link_line.set_data([], [])
        text_box.set_text("")
        return palm_trace, palm_point, handle_point, link_line, handle_line, text_box

    def update(i):
        px, pz = palm_pos[i, 0], palm_pos[i, 2]
        hx, hz = handle_pos[i, 0], handle_pos[i, 2]

        palm_trace.set_data(palm_pos[: i + 1, 0], palm_pos[: i + 1, 2])
        palm_point.set_data([px], [pz])
        handle_point.set_data([hx], [hz])
        link_line.set_data([px, hx], [pz, hz])

        text_box.set_text(
            f"t = {i}\n"
            f"door_hinge = {door_hinge[i]:.3f}\n"
            f"latch = {latch[i]:.3f}\n"
            f"distance = {dist[i]:.3f}\n"
            f"door_open = {door_open_flag[i]:.0f}"
        )
        return palm_trace, palm_point, handle_point, link_line, handle_line, text_box

    interval = int(1000 / max(fps, 1))
    ani = FuncAnimation(fig, update, frames=T, init_func=init, interval=interval, blit=True)
    ani.save(save_path, writer="pillow", fps=fps)
    return fig


def load_rollout(path: Path, max_steps: int):
    data = np.load(path)
    pred = data["pred_states"].astype(np.float32)
    gt = data["gt_states"].astype(np.float32)
    if pred.shape != gt.shape:
        raise ValueError(f"{path} 中 pred_states 和 gt_states 形状不一致：{pred.shape} vs {gt.shape}")
    if pred.ndim != 2 or pred.shape[1] < 39:
        raise ValueError(f"rollout状态应为[T,D]且至少包含39维，当前是{pred.shape}")
    if max_steps > 0:
        pred = pred[: max_steps + 1]
        gt = gt[: max_steps + 1]
    return pred, gt


def rollout_step_mse(pred: np.ndarray, gt: np.ndarray):
    return np.mean((pred[1:] - gt[1:]) ** 2, axis=1)


def build_rollout_error_plot(rollout_files, save_path: Path, max_steps: int):
    curves = []
    for path in rollout_files:
        pred, gt = load_rollout(path, max_steps)
        curves.append(rollout_step_mse(pred, gt))

    min_len = min(len(curve) for curve in curves)
    curves = np.stack([curve[:min_len] for curve in curves], axis=0)
    steps = np.arange(1, min_len + 1)
    mean_curve = curves.mean(axis=0)
    std_curve = curves.std(axis=0)

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=180)
    for idx, curve in enumerate(curves):
        ax.plot(steps, curve, color="#9AA0A6", alpha=0.35, linewidth=1.2, label="Episode MSE" if idx == 0 else None)
    ax.plot(steps, mean_curve, color="#1F77B4", linewidth=2.6, marker="o", markersize=4, label="Mean MSE")
    ax.fill_between(steps, mean_curve - std_curve, mean_curve + std_curve, color="#1F77B4", alpha=0.18, label="Mean +/- Std")
    ax.set_xlabel("Rollout Step")
    ax.set_ylabel("MSE per State Vector")
    ax.set_title("Rollout Error Accumulation")
    ax.grid(True, alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig, mean_curve


def build_rollout_comparison(pred: np.ndarray, gt: np.ndarray, save_path: Path):
    dim_names = {
        27: "Latch",
        28: "Door hinge",
        29: "Palm x",
        30: "Palm y",
        31: "Palm z",
        35: "Relative x",
        36: "Relative y",
        37: "Relative z",
        38: "Door open flag",
    }
    candidate_dims = [27, 28, 38]
    dim_error = np.mean((pred - gt) ** 2, axis=0)
    for dim in np.argsort(dim_error)[::-1]:
        dim = int(dim)
        if dim not in candidate_dims:
            candidate_dims.append(dim)
        if len(candidate_dims) >= 5:
            break

    candidate_dims = [dim for dim in candidate_dims if dim < pred.shape[1]]
    t = np.arange(pred.shape[0])
    fig, axes = plt.subplots(len(candidate_dims) + 1, 1, figsize=(10, 2.1 * (len(candidate_dims) + 1)), dpi=180, sharex=True)

    for ax, dim in zip(axes[:-1], candidate_dims):
        name = dim_names.get(dim, f"Dim {dim}")
        ax.plot(t, gt[:, dim], color="#1F77B4", linewidth=2, label="Ground Truth")
        ax.plot(t, pred[:, dim], color="#FF7F0E", linewidth=2, linestyle="--", label="Prediction")
        ax.set_ylabel(name)
        ax.grid(True, alpha=0.45)

    step_l2 = np.linalg.norm(pred - gt, axis=1)
    axes[-1].plot(t, step_l2, color="#D62728", linewidth=2.2)
    axes[-1].fill_between(t, 0, step_l2, color="#D62728", alpha=0.12)
    axes[-1].set_ylabel("State L2 error")
    axes[-1].set_xlabel("Step")
    axes[-1].grid(True, alpha=0.45)
    axes[0].legend(loc="best")
    fig.suptitle("Ground Truth vs Rollout Prediction")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def build_rollout_animation(pred: np.ndarray, gt: np.ndarray, save_path: Path, fps: int):
    pred_palm = pred[:, 29:32]
    gt_palm = gt[:, 29:32]
    pred_handle = pred[:, 32:35]
    gt_handle = gt[:, 32:35]
    T = len(gt)

    fig, ax = plt.subplots(figsize=(7, 7), dpi=140)
    ax.set_title("Rollout Prediction vs Ground Truth (x-z)")
    ax.set_xlabel("x")
    ax.set_ylabel("z")
    all_x = np.concatenate([pred_palm[:, 0], gt_palm[:, 0], pred_handle[:, 0], gt_handle[:, 0]])
    all_z = np.concatenate([pred_palm[:, 2], gt_palm[:, 2], pred_handle[:, 2], gt_handle[:, 2]])
    margin = 0.05
    ax.set_xlim(all_x.min() - margin, all_x.max() + margin)
    ax.set_ylim(all_z.min() - margin, all_z.max() + margin)
    ax.grid(True, alpha=0.45)

    gt_line, = ax.plot([], [], color="#1F77B4", linewidth=2.2, label="GT palm")
    pred_line, = ax.plot([], [], color="#FF7F0E", linewidth=2.2, linestyle="--", label="Pred palm")
    gt_point, = ax.plot([], [], "o", color="#1F77B4", markersize=7)
    pred_point, = ax.plot([], [], "s", color="#FF7F0E", markersize=6)
    handle_line, = ax.plot(gt_handle[:, 0], gt_handle[:, 2], color="#555555", linewidth=1.5, alpha=0.7, label="GT handle")
    text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", bbox=dict(facecolor="white", edgecolor="#CCCCCC", alpha=0.9))
    ax.legend(loc="best")

    def init():
        gt_line.set_data([], [])
        pred_line.set_data([], [])
        gt_point.set_data([], [])
        pred_point.set_data([], [])
        text.set_text("")
        return gt_line, pred_line, gt_point, pred_point, handle_line, text

    def update(i):
        gt_line.set_data(gt_palm[: i + 1, 0], gt_palm[: i + 1, 2])
        pred_line.set_data(pred_palm[: i + 1, 0], pred_palm[: i + 1, 2])
        gt_point.set_data([gt_palm[i, 0]], [gt_palm[i, 2]])
        pred_point.set_data([pred_palm[i, 0]], [pred_palm[i, 2]])
        text.set_text(f"t={i}\nstate_l2={np.linalg.norm(pred[i] - gt[i]):.3f}")
        return gt_line, pred_line, gt_point, pred_point, handle_line, text

    interval = int(1000 / max(fps, 1))
    ani = FuncAnimation(fig, update, frames=T, init_func=init, interval=interval, blit=True)
    ani.save(save_path, writer="pillow", fps=fps)
    return fig


def main():
    args = parse_args()
    setup_style()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.rollout_npz or args.rollout_dir:
        rollout_files = []
        if args.rollout_dir:
            rollout_files.extend(sorted(Path(args.rollout_dir).glob("rollout_episode_*.npz")))
        if args.rollout_npz:
            rollout_files.append(Path(args.rollout_npz))
        if not rollout_files:
            raise FileNotFoundError("没有找到 rollout .npz 文件")

        error_path = output_dir / args.error_name
        fig_error, mean_curve = build_rollout_error_plot(rollout_files, error_path, args.max_steps)
        pred, gt = load_rollout(rollout_files[0], args.max_steps)
        comparison_path = output_dir / args.comparison_name
        gif_path = output_dir / args.gif_name
        fig_comparison = build_rollout_comparison(pred, gt, comparison_path)
        fig_anim = build_rollout_animation(pred, gt, gif_path, args.fps)
        print(f"Saved rollout error plot: {error_path}")
        print(f"Saved rollout comparison: {comparison_path}")
        print(f"Saved rollout animation: {gif_path}")
        print(f"Mean rollout MSE first={mean_curve[0]:.6f}, last={mean_curve[-1]:.6f}, max={mean_curve.max():.6f}")
        if not args.no_show:
            plt.show()
        else:
            plt.close(fig_error)
            plt.close(fig_comparison)
            plt.close(fig_anim)
        return

    obs_seq = load_observation_trajectory(
        dataset_id=args.dataset_id,
        episode_idx=args.episode_idx,
        max_steps=args.max_steps,
        obs_path=args.obs_path,
    )

    png_path = output_dir / args.png_name
    gif_path = output_dir / args.gif_name

    fig_dashboard, metrics = build_dashboard(obs_seq, png_path)
    fig_anim = build_animation(metrics, gif_path, args.fps)

    print(f"Saved dashboard: {png_path}")
    print(f"Saved animation: {gif_path}")

    if not args.no_show:
        plt.show()
    else:
        plt.close(fig_dashboard)
        plt.close(fig_anim)


if __name__ == "__main__":
    main()
