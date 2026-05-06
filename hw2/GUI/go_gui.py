from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import messagebox
from tkinter import font as tkfont

from ai_agent import CheckpointPolicyAI
from go_engine import BLACK, EMPTY, WHITE, GoEngine


class GoGUIApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("7x7 Go: Human vs AI")

        self.n = 7
        self.cell = 72
        self.margin = 42
        self.board_px = self.margin * 2 + (self.n - 1) * self.cell

        self.engine = GoEngine(n=self.n)
        checkpoint = (
            Path(__file__).resolve().parents[2]
            / "hw3"
            / "alphazero"
            / "checkpoint"
            / "mynet_7x7_cnn_1"
            / "best.pth.tar"
        )
        self.ai = CheckpointPolicyAI(checkpoint, board_size=self.n)

        self.human_color = BLACK
        self.ai_last_value = 0.0
        self.ai_pending = False

        self.font_family = self._pick_cjk_font()

        self.status_var = tk.StringVar(value="Initializing...")
        self.info_var = tk.StringVar(value="")

        self._build_ui()
        self.start_new_game(human_color=BLACK)

    def _pick_cjk_font(self) -> str:
        candidates = [
            "Microsoft YaHei UI",
            "Microsoft YaHei",
            "SimHei",
            "Noto Sans CJK SC",
            "PingFang SC",
            "Heiti SC",
            "Arial Unicode MS",
        ]
        available = set(tkfont.families(self.root))
        for name in candidates:
            if name in available:
                return name
        return "TkDefaultFont"

    def _build_ui(self) -> None:
        top = tk.Frame(self.root)
        top.pack(fill=tk.X, padx=10, pady=8)

        status_label = tk.Label(top, textvariable=self.status_var, font=(self.font_family, 11, "bold"))
        status_label.pack(anchor=tk.W)

        info_label = tk.Label(top, textvariable=self.info_var, fg="#444", font=(self.font_family, 10))
        info_label.pack(anchor=tk.W, pady=(4, 0))

        self.canvas = tk.Canvas(
            self.root,
            width=self.board_px,
            height=self.board_px,
            bg="#D9A85B",
            highlightthickness=0,
        )
        self.canvas.pack(padx=10, pady=6)
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        control = tk.Frame(self.root)
        control.pack(fill=tk.X, padx=10, pady=(0, 10))

        btn_font = (self.font_family, 10)
        tk.Button(control, text="Reset (Human Black)", font=btn_font, command=lambda: self.start_new_game(BLACK)).pack(side=tk.LEFT, padx=4)
        tk.Button(control, text="Reset (Human White)", font=btn_font, command=lambda: self.start_new_game(WHITE)).pack(side=tk.LEFT, padx=4)
        tk.Button(control, text="PASS", font=btn_font, command=self.on_human_pass).pack(side=tk.LEFT, padx=4)
        tk.Button(control, text="Exit", font=btn_font, command=self.root.destroy).pack(side=tk.RIGHT, padx=4)

    def start_new_game(self, human_color: int) -> None:
        self.human_color = human_color
        self.ai_last_value = 0.0
        self.ai_pending = False
        self.engine.reset()

        if self.ai.ready:
            self.info_var.set("AI loaded: hw3/alphazero/checkpoint/mynet_7x7_cnn_1/best.pth.tar")
        else:
            self.info_var.set(f"AI load failed. Falling back to random moves. Error: {self.ai.error_message}")

        self.draw_board()
        self.update_status("New game started")

        if self.engine.current_player != self.human_color:
            self._schedule_ai_move(180)

    def update_status(self, detail: str = "") -> None:
        black_score, white_score = self.engine.compute_score()
        human_str = "Black" if self.human_color == BLACK else "White"
        ai_str = "White" if self.human_color == BLACK else "Black"

        if self.engine.ended:
            if self.engine.winner == BLACK:
                winner_str = "Black wins"
            elif self.engine.winner == WHITE:
                winner_str = "White wins"
            else:
                winner_str = "Draw"

            status = (
                f"Game over | Result: {winner_str} | "
                f"Black {black_score:.1f} : White {white_score:.1f}"
            )
            self.status_var.set(status)
            return

        turn_str = "Black" if self.engine.current_player == BLACK else "White"
        status = (
            f"Turn: {turn_str} | Human: {human_str} | AI: {ai_str} | "
            f"Estimated score: Black {black_score:.1f} : White {white_score:.1f}"
        )
        if detail:
            status = f"{status} | {detail}"
        self.status_var.set(status)

    def board_to_canvas(self, x: int, y: int) -> tuple[int, int]:
        cx = self.margin + y * self.cell
        cy = self.margin + x * self.cell
        return cx, cy

    def draw_board(self) -> None:
        self.canvas.delete("all")

        x0 = self.margin
        y0 = self.margin
        x1 = self.margin + (self.n - 1) * self.cell
        y1 = self.margin + (self.n - 1) * self.cell

        # Board area.
        self.canvas.create_rectangle(x0 - 24, y0 - 24, x1 + 24, y1 + 24, fill="#D9A85B", outline="#D9A85B")

        # Grid lines.
        for i in range(self.n):
            p = self.margin + i * self.cell
            self.canvas.create_line(x0, p, x1, p, width=2, fill="#2B1A0E")
            self.canvas.create_line(p, y0, p, y1, width=2, fill="#2B1A0E")

        # Star point for 7x7.
        star = self.margin + (self.n // 2) * self.cell
        self.canvas.create_oval(star - 4, star - 4, star + 4, star + 4, fill="#2B1A0E", outline="#2B1A0E")

        # Stones.
        r = int(self.cell * 0.39)
        for x in range(self.n):
            for y in range(self.n):
                stone = int(self.engine.board[x, y])
                if stone == EMPTY:
                    continue
                cx, cy = self.board_to_canvas(x, y)
                if stone == BLACK:
                    self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#111", outline="#000", width=2)
                else:
                    self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, fill="#F6F6F6", outline="#666", width=2)

        # Last move marker.
        if self.engine.last_move is not None:
            lx, ly = self.engine.last_move
            cx, cy = self.board_to_canvas(lx, ly)
            self.canvas.create_oval(cx - 6, cy - 6, cx + 6, cy + 6, outline="#FF3B30", width=2)

        # Ko marker.
        if self.engine.ko_point is not None:
            kx, ky = self.engine.ko_point
            cx, cy = self.board_to_canvas(kx, ky)
            self.canvas.create_rectangle(cx - 8, cy - 8, cx + 8, cy + 8, outline="#007AFF", width=2)

    def _event_to_coord(self, event_x: int, event_y: int) -> tuple[int, int] | None:
        yy = round((event_x - self.margin) / self.cell)
        xx = round((event_y - self.margin) / self.cell)
        if not (0 <= xx < self.n and 0 <= yy < self.n):
            return None

        cx, cy = self.board_to_canvas(xx, yy)
        if abs(event_x - cx) > self.cell * 0.36 or abs(event_y - cy) > self.cell * 0.36:
            return None
        return xx, yy

    def on_canvas_click(self, event: tk.Event) -> None:
        if self.engine.ended:
            return
        if self.ai_pending:
            self.update_status("AI is thinking, please wait")
            return
        if self.engine.current_player != self.human_color:
            self.update_status("AI is thinking, please wait")
            return

        coord = self._event_to_coord(event.x, event.y)
        if coord is None:
            return

        x, y = coord
        action = self.engine.coord_to_action(x, y)
        self._play_human_action(action)

    def _play_human_action(self, action: int) -> None:
        if not self.engine.is_legal_action(action):
            self.update_status("Illegal move (occupied / suicide / ko)")
            return

        try:
            result = self.engine.play_action(action)
        except ValueError as ex:
            self.update_status(f"Move failed: {ex}")
            return

        if action == self.engine.pass_action:
            detail = "You played PASS"
        else:
            x, y = self.engine.action_to_coord(action)
            detail = f"You played: ({x + 1}, {y + 1})"

        self.draw_board()
        self.update_status(detail)

        if result.done:
            self._on_game_end()
            return

        self._schedule_ai_move(120)

    def on_human_pass(self) -> None:
        if self.engine.ended:
            return
        if self.ai_pending:
            self.update_status("AI is thinking, please wait")
            return
        if self.engine.current_player != self.human_color:
            self.update_status("Not your turn")
            return
        self._play_human_action(self.engine.pass_action)

    def ai_move(self) -> None:
        self.ai_pending = False
        if self.engine.ended:
            return
        if self.engine.current_player == self.human_color:
            return

        try:
            action, value = self.ai.choose_action(self.engine)
        except Exception as ex:
            legal = self.engine.legal_actions()
            board_moves = [a for a in legal if a != self.engine.pass_action]
            action = board_moves[0] if board_moves else self.engine.pass_action
            value = 0.0
            self.info_var.set(f"AI inference error. Falling back to a default move. Error: {ex}")

        self.ai_last_value = value

        if not self.engine.is_legal_action(action):
            action = self.engine.pass_action

        try:
            result = self.engine.play_action(action)
        except ValueError:
            # Final fallback for unexpected illegal move.
            action = self.engine.pass_action
            result = self.engine.play_action(action)

        if action == self.engine.pass_action:
            detail = f"AI played PASS (v={self.ai_last_value:.3f})"
        else:
            x, y = self.engine.action_to_coord(action)
            detail = f"AI played: ({x + 1}, {y + 1}) (v={self.ai_last_value:.3f})"

        self.draw_board()
        self.update_status(detail)

        if result.done:
            self._on_game_end()

    def _schedule_ai_move(self, delay_ms: int = 120) -> None:
        if self.engine.ended:
            return
        if self.engine.current_player == self.human_color:
            return
        self.ai_pending = True
        self.root.after(delay_ms, self.ai_move)

    def _on_game_end(self) -> None:
        self.draw_board()
        self.update_status("Game ended")

        black_score, white_score = self.engine.compute_score()
        if self.engine.winner == BLACK:
            winner = "Black wins"
        elif self.engine.winner == WHITE:
            winner = "White wins"
        else:
            winner = "Draw"

        messagebox.showinfo(
            "Game Over",
            f"{winner}\nBlack {black_score:.1f} : White {white_score:.1f}",
        )


def main() -> None:
    root = tk.Tk()
    app = GoGUIApp(root)
    app.draw_board()
    root.mainloop()


if __name__ == "__main__":
    main()
