"""MH6832 Assignment 1 -- Task 1: value iteration (Figure 1).

Run:    python task1_value_iteration.py            (saves the figure, then shows it)
        python task1_value_iteration.py --no-show  (saves the figure without opening a window)
Output: figures/value_iteration.pdf   (Figure 1: v_k(x0) against sweep k)
        figures/value_iteration.png   (the same figure as an image)
        results/task1.txt             (the numbers quoted in the report)

The file is self-contained: the market, grid, menu and transition model are
defined in the COMMON SETUP block below (an unchanged copy of common.py).
"""
import os
import sys

import matplotlib.pyplot as plt

# ===== COMMON SETUP: BEGIN =====
import itertools

import numpy as np

# ---- Market: d = 10 stocks, weekly return is R_UP[i] with prob. P_UP[i], else R_DOWN[i]
R_UP = np.array([0.03, 0.04, 0.05, 0.06, 0.07, 0.09, 0.11, 0.14, 0.17, 0.20])
R_DOWN = np.array([-0.02, -0.03, -0.04, -0.05, -0.06, -0.07, -0.09, -0.11, -0.13, -0.15])
P_UP = np.array([0.60, 0.58, 0.57, 0.56, 0.55, 0.54, 0.53, 0.52, 0.51, 0.50])
D_STOCKS = len(P_UP)

# ---- Wealth grid: L = g_0 < ... < g_{m-1} < H, x0 on the grid
L, X0, H, STEP = 50.0, 100.0, 150.0, 5.0
GRID = np.arange(L, H, STEP)          # 50, 55, ..., 145  (m = 20 wealth levels)
M_STATES = len(GRID)
LOW, HIGH = M_STATES, M_STATES + 1    # indices of the two absorbing terminal states
S0 = int(np.where(GRID == X0)[0][0])  # index of the starting wealth x0

# ---- Preferences: reward U(y) = 1 - exp(-ALPHA * y), weekly discount GAMMA
ALPHA = 0.015
GAMMA = 0.90

# ---- Portfolio menu D: dollars invested in stocks 1..10 (the rest stays in cash)
MENU = [
    ("Def50",  [10, 10, 10, 10, 10, 0, 0, 0, 0, 0]),     # $10 in each of stocks 1-5
    ("Bal50",  [5, 5, 5, 5, 5, 5, 5, 5, 5, 5]),          # $5 in each of the 10 stocks
    ("Gro50",  [0, 0, 0, 0, 0, 10, 10, 10, 10, 10]),     # $10 in each of stocks 6-10
    ("One50",  [0, 0, 0, 0, 0, 0, 0, 0, 0, 50]),         # $50 in stock 10
    ("Bal100", [10, 10, 10, 10, 10, 10, 10, 10, 10, 10]),  # $10 in each of the 10 stocks
    ("Gro100", [0, 0, 0, 0, 0, 20, 20, 20, 20, 20]),     # $20 in each of stocks 6-10
    ("Two100", [0, 0, 0, 0, 0, 0, 0, 0, 50, 50]),        # $50 in each of stocks 9 and 10
]
NAMES = [name for name, _ in MENU]
ACTIONS = np.array([amounts for _, amounts in MENU], dtype=float)   # shape (7, 10)
N_ACTIONS = len(MENU)
COST = ACTIONS.sum(axis=1)                                          # b(a)
FEASIBLE = COST[None, :] <= GRID[:, None]                           # A(x): shape (20, 7)


def utility(y):
    """Reward U_alpha(y) = 1 - exp(-alpha * y), computed from wealth BEFORE projection."""
    return 1.0 - np.exp(-ALPHA * y)


def project(y):
    """Phi_G: index of the next state for pre-projection wealth y (scalar or array).

    Returns LOW if y < L, HIGH if y >= H, otherwise the index of the largest
    grid point <= y. y is first rounded to 1e-9 dollars so that binary
    floating-point noise (e.g. 104.99999999999999 instead of 105) cannot move a
    value across a grid boundary.
    """
    y = np.round(np.asarray(y, dtype=float), 9)
    idx = np.floor((y - L) / STEP).astype(int)
    idx = np.where(y < L, LOW, idx)
    idx = np.where(y >= H, HIGH, idx)
    return idx


def portfolio_pnl(returns):
    """Weekly profit a . Z for every outcome (rows) and every portfolio (columns).

    The sum is taken stock by stock with plain elementwise arithmetic, which
    gives bit-identical numbers on every machine (a library matrix product can
    differ in the last digit from one platform to another).
    """
    pnl = np.zeros((returns.shape[0], N_ACTIONS))
    for i in range(D_STOCKS):
        pnl += returns[:, [i]] * ACTIONS[:, i]           # dollars in stock i times its return
    return pnl


def build_model():
    """Known market law, by direct enumeration of the 2^10 = 1024 weekly outcomes.

    Returns
      R[s, a]     expected one-week reward E[U(y)] when action a is taken at GRID[s]
      P[s, a, t]  probability that the next state is t (t = 0..m-1, LOW, HIGH)
    Entries of infeasible (s, a) pairs are left at zero; use FEASIBLE to mask them.
    """
    ups = np.array(list(itertools.product([0, 1], repeat=D_STOCKS)))    # (1024, 10)
    returns = np.where(ups == 1, R_UP, R_DOWN)                          # Z for each outcome
    prob = np.prod(np.where(ups == 1, P_UP, 1.0 - P_UP), axis=1)        # P(outcome)
    pnl = portfolio_pnl(returns)                                        # a . Z, (1024, 7)
    R = np.zeros((M_STATES, N_ACTIONS))
    P = np.zeros((M_STATES, N_ACTIONS, M_STATES + 2))
    for s in range(M_STATES):
        for a in range(N_ACTIONS):
            if FEASIBLE[s, a]:
                y = GRID[s] + pnl[:, a]                  # wealth before projection
                R[s, a] = np.sum(prob * utility(y))
                np.add.at(P[s, a], project(y), prob)
    return R, P
# ===== COMMON SETUP: END =====

ETA = 1e-10   # stopping tolerance: stop when max_x |v_{k+1}(x) - v_k(x)| <= ETA


def q_values(R, P, v):
    """q(x, a) = E[U(y) + gamma * v(Phi(y))]; infeasible actions get -inf."""
    q = R + GAMMA * (P @ v)
    return np.where(FEASIBLE, q, -np.inf)


def value_iteration(R, P, eta=ETA):
    """Synchronous value iteration from v_0 = 0.

    v has m + 2 entries: the m grid points, then Low and High, whose values
    stay at zero. Returns the final v and the list [v_0(x0), v_1(x0), ...].
    """
    v = np.zeros(M_STATES + 2)
    history = [v[S0]]
    while True:
        v_new = np.zeros(M_STATES + 2)
        v_new[:M_STATES] = q_values(R, P, v).max(axis=1)   # one sweep over every x in G
        delta = np.max(np.abs(v_new - v))
        v = v_new
        history.append(v[S0])
        if delta <= eta:
            return v, history


def show_figure():
    """Open the figure in a window (or in the IDE's plot panel) after it has been saved.

    Skipped with --no-show, and on machines without a display, where matplotlib
    falls back to a file-only backend.
    """
    file_only = {"agg", "pdf", "ps", "svg", "cairo", "template"}
    if "--no-show" in sys.argv or plt.get_backend().lower() in file_only:
        return
    print("Showing Figure 1 -- close the figure window to finish.")
    plt.show()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "figures"), exist_ok=True)
    os.makedirs(os.path.join(here, "results"), exist_ok=True)

    R, P = build_model()
    v, history = value_iteration(R, P)
    q = q_values(R, P, v)
    greedy = q.argmax(axis=1)          # ties: the first portfolio in menu order
    sweeps = len(history) - 1

    lines = []
    lines.append("Task 1: value iteration, v_0 = 0, tolerance eta = %g" % ETA)
    lines.append("Sweeps until stop: %d" % sweeps)
    lines.append("Final value v(x0 = %g) = %.6f" % (X0, v[S0]))
    lines.append("Greedy portfolio at x0: %s" % NAMES[greedy[S0]])
    lines.append("q(x0, a): " + ", ".join(
        "%s=%.6f" % (NAMES[a], q[S0, a]) for a in range(N_ACTIONS) if FEASIBLE[S0, a]))
    lines.append("")
    lines.append("wealth   v(x)        greedy portfolio")
    for s in range(M_STATES):
        lines.append("%6g   %.6f   %s" % (GRID[s], v[s], NAMES[greedy[s]]))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(here, "results", "task1.txt"), "w") as f:
        f.write(text + "\n")

    # ---- Figure 1: v_k(x0) against sweep number k
    fig, ax = plt.subplots(figsize=(6.4, 1.6))
    ax.plot(range(sweeps + 1), history, color="#257de0", linewidth=2)
    ax.axhline(v[S0], color="#666666", linewidth=0.8, linestyle="--")
    ax.annotate("final value %.4f" % v[S0], xy=(sweeps, v[S0]), xytext=(0, -6),
                textcoords="offset points", ha="right", va="top", fontsize=9, color="#191919")
    ax.set_xlabel("sweep $k$")
    ax.set_ylabel("$v_k(x_0)$")
    ax.set_xlim(0, sweeps)
    ax.set_ylim(0, None)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = os.path.join(here, "figures", "value_iteration.pdf")
    fig.savefig(out)                                   # the file used in the report
    fig.savefig(out[:-4] + ".png", dpi=200)            # same figure, easy to open anywhere
    print("\nFigure 1 saved to %s (and .png)" % out)
    show_figure()


if __name__ == "__main__":
    main()
