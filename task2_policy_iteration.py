"""MH6832 Assignment 1 -- Task 2: policy iteration (Figure 2 and Table 1).

Run:    python task2_policy_iteration.py            (saves the figure, then shows it)
        python task2_policy_iteration.py --no-show  (saves the figure without opening a window)
Output: figures/policy_iteration.pdf   (Figure 2: v_{pi_j}(x0) against policy round j)
        figures/policy_iteration.png   (the same figure as an image)
        results/task2.txt              (Table 1 and the numbers quoted in the report)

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

INITIAL_PORTFOLIO = "Def50"   # initial policy pi_0: this portfolio at every wealth level
TIE_TOL = 1e-12               # switch portfolio only if q improves by more than this
ETA = 1e-10                   # tolerance of the value-iteration run used for comparison
TABLE_WEALTH = [50, 60, 80, 100, 140, 145]   # wealth levels shown in Table 1


def q_values(R, P, v):
    """q(x, a) = E[U(y) + gamma * v(Phi(y))]; infeasible actions get -inf."""
    q = R + GAMMA * (P @ v)
    return np.where(FEASIBLE, q, -np.inf)


def evaluate_policy(R, P, policy):
    """Exact policy evaluation under the known law.

    For a deterministic policy the Bellman equations are linear:
        v(x) = R[x, pi(x)] + gamma * sum_x' P[x, pi(x), x'] v(x'),   v(Low) = v(High) = 0.
    They are solved directly as the m x m system (I - gamma * P_pi) v = r_pi.
    Returns v with m + 2 entries (the two terminal values are zero).
    """
    rows = np.arange(M_STATES)
    r_pi = R[rows, policy]
    P_pi = P[rows, policy][:, :M_STATES]          # transitions among the non-terminal states
    v = np.zeros(M_STATES + 2)
    v[:M_STATES] = np.linalg.solve(np.eye(M_STATES) - GAMMA * P_pi, r_pi)
    return v


def improve_policy(q, policy):
    """Greedy improvement; the current portfolio is kept in a tie (within TIE_TOL)."""
    new_policy = policy.copy()
    for s in range(M_STATES):
        best = int(np.argmax(q[s]))
        if q[s, best] > q[s, policy[s]] + TIE_TOL:
            new_policy[s] = best
    return new_policy


def policy_iteration(R, P):
    """Alternate evaluation and greedy improvement until the policy is unchanged.

    Returns the list of policies pi_0, pi_1, ..., pi_J and their value functions.
    """
    policy = np.full(M_STATES, NAMES.index(INITIAL_PORTFOLIO))
    assert np.all(FEASIBLE[np.arange(M_STATES), policy])       # pi_0 is feasible everywhere
    policies, values = [], []
    while True:
        v = evaluate_policy(R, P, policy)
        policies.append(policy)
        values.append(v)
        new_policy = improve_policy(q_values(R, P, v), policy)
        if np.array_equal(new_policy, policy):
            return policies, values
        policy = new_policy


def value_iteration(R, P, eta=ETA):
    """The Task 1 algorithm, repeated here only to compare its result with policy iteration."""
    v = np.zeros(M_STATES + 2)
    while True:
        v_new = np.zeros(M_STATES + 2)
        v_new[:M_STATES] = q_values(R, P, v).max(axis=1)
        delta = np.max(np.abs(v_new - v))
        v = v_new
        if delta <= eta:
            return v


def show_figure():
    """Open the figure in a window (or in the IDE's plot panel) after it has been saved.

    Skipped with --no-show, and on machines without a display, where matplotlib
    falls back to a file-only backend.
    """
    file_only = {"agg", "pdf", "ps", "svg", "cairo", "template"}
    if "--no-show" in sys.argv or plt.get_backend().lower() in file_only:
        return
    print("Showing Figure 2 -- close the figure window to finish.")
    plt.show()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "figures"), exist_ok=True)
    os.makedirs(os.path.join(here, "results"), exist_ok=True)

    R, P = build_model()
    policies, values = policy_iteration(R, P)
    J = len(policies) - 1                       # index of the final (unchanged) policy
    v_pi, pi_final = values[-1], policies[-1]
    rows = np.arange(M_STATES)

    lines = []
    lines.append("Task 2: policy iteration")
    lines.append("Initial policy pi_0: %s at every wealth level" % INITIAL_PORTFOLIO)
    lines.append("Evaluation: exact linear solve of (I - gamma P_pi) v = r_pi; tie tolerance %g" % TIE_TOL)
    lines.append("Policy unchanged after %d improvement rounds (pi_%d = pi_%d)" % (J, J, J + 1))
    lines.append("")
    lines.append("Figure 2 data: round j, v_{pi_j}(x0), states changed by the next improvement")
    for j in range(J + 1):
        changed = int(np.sum(policies[j + 1] != policies[j])) if j < J else 0
        lines.append("  j=%d   %.6f   %d" % (j, values[j][S0], changed))
    residual = max(np.max(np.abs(values[j][:M_STATES]
                                 - (R[rows, policies[j]] + GAMMA * P[rows, policies[j]] @ values[j])))
                   for j in range(J + 1))
    lines.append("Largest evaluation residual max|v - (r_pi + gamma P_pi v)| over all rounds: %.1e" % residual)
    lines.append("")
    lines.append("Table 1: portfolios at selected wealth levels")
    lines.append("  wealth   initial (pi_0)   after 1st improvement (pi_1)   final (pi_%d)" % J)
    for x in TABLE_WEALTH:
        s = int(np.where(GRID == x)[0][0])
        lines.append("  %6g   %-14s   %-28s   %s" % (x, NAMES[policies[0][s]], NAMES[policies[1][s]],
                                                      NAMES[pi_final[s]]))
    lines.append("")
    lines.append("All policy rounds (one column per round):")
    lines.append("  wealth   " + "   ".join("pi_%d    " % j for j in range(J + 1)) + "  v_final(x)")
    for s in range(M_STATES):
        lines.append("  %6g   " % GRID[s] + "   ".join("%-8s" % NAMES[policies[j][s]] for j in range(J + 1))
                     + "  %.6f" % v_pi[s])

    # ---- comparison with Task 1 (value iteration)
    v_vi = value_iteration(R, P)
    greedy_vi = q_values(R, P, v_vi).argmax(axis=1)
    diff = np.max(np.abs(v_vi[:M_STATES] - v_pi[:M_STATES]))
    lines.append("")
    lines.append("Comparison with Task 1 (value iteration, eta = %g):" % ETA)
    lines.append("  v_PI(x0) = %.6f,  v_VI(x0) = %.6f" % (v_pi[S0], v_vi[S0]))
    lines.append("  max over the grid |v_VI(x) - v_PI(x)| = %.2e   (bound gamma/(1-gamma)*eta = %.1e)"
                 % (diff, GAMMA / (1 - GAMMA) * ETA))
    differing = [GRID[s] for s in range(M_STATES) if greedy_vi[s] != pi_final[s]]
    if differing:
        lines.append("  Wealth levels where the two portfolio choices differ: %s" % differing)
    else:
        lines.append("  The two methods choose the same portfolio at all %d wealth levels (no ties)." % M_STATES)
    q_final = q_values(R, P, v_pi)
    sorted_q = np.sort(q_final, axis=1)
    lines.append("  Smallest gap between the best and second-best q over the grid: %.2e"
                 % np.min(sorted_q[:, -1] - sorted_q[:, -2]))
    lines.append("Benchmark for Task 3: v*(x0) = %.6f" % v_pi[S0])
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(here, "results", "task2.txt"), "w") as f:
        f.write(text + "\n")

    # ---- Figure 2: v_{pi_j}(x0) against policy round j
    y = [values[j][S0] for j in range(J + 1)]
    fig, ax = plt.subplots(figsize=(6.4, 1.6))
    ax.plot(range(J + 1), y, color="#257de0", linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, clip_on=False, zorder=3)
    for j in range(J + 1):                             # value label next to every point
        last = j == J
        ax.annotate("%.4f" % y[j], xy=(j, y[j]), xytext=(-4 if last else 9, -9),
                    textcoords="offset points", ha="right" if last else "left", va="top",
                    fontsize=9, color="#191919")
    span = max(y) - min(y)
    ax.set_ylim(min(y) - 0.60 * span, max(y) + 0.12 * span)   # room for the labels below the points
    ax.set_xlabel("policy round $j$")
    ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    ax.set_xticks(range(J + 1))
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = os.path.join(here, "figures", "policy_iteration.pdf")
    fig.savefig(out)                                   # the file used in the report
    fig.savefig(out[:-4] + ".png", dpi=200)            # same figure, easy to open anywhere
    print("\nFigure 2 saved to %s (and .png)" % out)
    show_figure()


if __name__ == "__main__":
    main()
