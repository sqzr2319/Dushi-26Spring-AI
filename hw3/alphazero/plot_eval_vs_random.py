import re, csv
import matplotlib.pyplot as plt

LOG = "log1.txt"
OUT_CSV = "eval_vs_random1.csv"
OUT_PNG = "eval_vs_random1.png"

iter_re = re.compile(r"Start Self-Play Iteration\s+(\d+)")
eval_re = re.compile(r"\[EVALUATION RESULT\]:(?!\()\s*win\s*(\d+),\s*lose\s*(\d+),\s*draw\s*(\d+)", re.IGNORECASE)

current_iter = None
rows = []
with open(LOG, "r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        m = iter_re.search(line)
        if m:
            current_iter = int(m.group(1))
        m2 = eval_re.search(line)
        if m2 and current_iter is not None:
            w, l, d = map(int, m2.groups())
            total = w + l + d
            win_rate = w/total if total>0 else 0.0
            nonlose = (w + d)/total if total>0 else 0.0
            rows.append((current_iter, w, l, d, total, win_rate, nonlose))

rows.sort(key=lambda r: r[0])
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["iter","win","lose","draw","total","win_rate","nonlose_rate"])
    writer.writerows(rows)

iters = [r[0] for r in rows]
win_rates = [r[5] for r in rows]
nonlose = [r[6] for r in rows]

plt.figure(figsize=(8,4))
plt.plot(iters, win_rates, marker="o", label="win_rate")
plt.plot(iters, nonlose, marker="s", label="non_lose_rate")
plt.xlabel("iteration")
plt.ylabel("rate")
plt.ylim(0,1)
plt.grid(True)
plt.legend()
plt.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
plt.show()