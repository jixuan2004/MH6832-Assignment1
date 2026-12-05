"""MH6832 Assignment 1 -- Task 3: first-visit Monte Carlo control (Figure 3 and Table 2).

Run:    python task3_monte_carlo.py            (saves the figure, then shows it)
        python task3_monte_carlo.py --no-show  (saves the figure without opening a window)
Output: figures/exploration_sensitivity.pdf   (Figure 3: optimality gap against training episodes)
        figures/exploration_sensitivity.png   (the same figure as an image)
        results/task3.txt                     (Table 2 and the numbers quoted in the report)

Three policies are trained from sampled weekly returns only:
  * exploring starts (Algorithm 4),
  * on-policy epsilon-greedy control with two fixed epsilons (Algorithm 5).
The known market law is used only to evaluate the frozen policies at the
checkpoints and to compute the benchmark v* by policy iteration.

The file is self-contained: the market, grid, menu and transition model are
defined in the COMMON SETUP block below (an unchanged copy of common.py).
"""
import os
import sys
import time

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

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

# ---- Experiment settings (all reported in the README and in the report)
EPSILONS = [0.05, 0.20]                 # the two fixed exploration rates
N_EPISODES = 300000                     # training budget of every run
CHECKPOINTS = [100, 300, 1000, 3000, 10000, 30000, 100000, 300000]
SEED_ES = 6832                          # seed of the exploring-starts run
SEED_EPS = [6833, 6834]                 # seeds of the two epsilon-greedy runs
SEED_TEST = 6835                        # seed of the fresh test episodes (Table 2)
N_TEST = 100000                         # fresh test episodes per final policy
INITIAL_PORTFOLIO = "Def50"             # initial greedy portfolio at every wealth level
# Tie rule: among equal q-hat values the portfolio that comes first in MENU is chosen.
# Exploring starts: (X0, A0) is drawn uniformly from the 110 feasible (wealth, portfolio) pairs.

BLOCK = 8192                            # random numbers are drawn in blocks of this many weeks
FEAS_LIST = [[a for a in range(N_ACTIONS) if FEASIBLE[s, a]] for s in range(M_STATES)]
PAIRS = [(s, a) for s in range(M_STATES) for a in FEAS_LIST[s]]
BIT_WEIGHTS = 2 ** np.arange(D_STOCKS - 1, -1, -1)   # up/down pattern -> outcome index


def build_simulator():
    """Game mechanics for sampled returns (no probabilities are used here).

    A week's outcome is the up/down pattern of the 10 stocks, coded as an
    index o in 0..1023 (stock 1 is the most significant bit). For every
    wealth level s and portfolio a the tables give
      REWARD[s][a][o] = U(y)  and  NEXT[s][a][o] = Phi_G(y),  y = x + a . Z(o).
    """
    ups = np.array(list(itertools.product([0, 1], repeat=D_STOCKS)))
    assert np.array_equal(ups @ BIT_WEIGHTS, np.arange(2 ** D_STOCKS))
    pnl = portfolio_pnl(np.where(ups == 1, R_UP, R_DOWN))
    reward = [[None] * N_ACTIONS for _ in range(M_STATES)]
    nxt = [[None] * N_ACTIONS for _ in range(M_STATES)]
    for s in range(M_STATES):
        for a in FEAS_LIST[s]:
            y = GRID[s] + pnl[:, a]
            reward[s][a] = utility(y).tolist()
            nxt[s][a] = project(y).tolist()
    return reward, nxt


def draw_block(rng):
    """Sample BLOCK weeks: 10 independent coin flips per week, plus two uniforms per week."""
    ups = rng.random((BLOCK, D_STOCKS)) < P_UP           # stock i goes up with probability P_UP[i]
    outcome = (ups @ BIT_WEIGHTS).tolist()
    return outcome, rng.random(BLOCK).tolist(), rng.random(BLOCK).tolist()


# ---------------------------------------------------------------- known law (evaluation only)
def q_values(R, P, v):
    q = R + GAMMA * (P @ v)
    return np.where(FEASIBLE, q, -np.inf)


def evaluate(R, P, pi):
    """Exact value of a (possibly random) policy pi[s, a] by solving (I - gamma P_pi) v = r_pi."""
    r_pi = np.sum(pi * R, axis=1)
    P_pi = np.einsum("sa,sat->st", pi, P)[:, :M_STATES]
    v = np.zeros(M_STATES + 2)
    v[:M_STATES] = np.linalg.solve(np.eye(M_STATES) - GAMMA * P_pi, r_pi)
    return v


def greedy_matrix(greedy):
    """Deterministic policy: probability one on the greedy portfolio."""
    pi = np.zeros((M_STATES, N_ACTIONS))
    pi[np.arange(M_STATES), greedy] = 1.0
    return pi


def eps_greedy_matrix(greedy, eps):
    """pi(a | x) = (1 - eps) 1{a = g(x)} + eps / |A(x)| on the feasible portfolios."""
    pi = np.where(FEASIBLE, eps / FEASIBLE.sum(axis=1, keepdims=True), 0.0)
    pi[np.arange(M_STATES), greedy] += 1.0 - eps
    return pi


def policy_iteration(R, P):
    """The Task 2 algorithm, repeated here to obtain the benchmark v* and the optimal policy."""
    policy = np.full(M_STATES, NAMES.index(INITIAL_PORTFOLIO))
    while True:
        v = evaluate(R, P, greedy_matrix(policy))
        q = q_values(R, P, v)
        new_policy = policy.copy()
        for s in range(M_STATES):
            best = int(np.argmax(q[s]))
            if q[s, best] > q[s, policy[s]] + 1e-12:
                new_policy[s] = best
        if np.array_equal(new_policy, policy):
            return v, policy
        policy = new_policy


def exit_statistics(P, pi):
    """Exact P(lower exit), P(upper exit) and mean weeks to exit from x0 under policy pi."""
    P_pi = np.einsum("sa,sat->st", pi, P)
    N = np.linalg.inv(np.eye(M_STATES) - P_pi[:, :M_STATES])
    return (N @ P_pi[:, LOW])[S0], (N @ P_pi[:, HIGH])[S0], (N @ np.ones(M_STATES))[S0]


# ---------------------------------------------------------------- training (sampled returns only)
def train(mode, eps, seed, reward, nxt, R, P, v_star, n_episodes=N_EPISODES, checkpoints=CHECKPOINTS):
    """First-visit Monte Carlo control.

    mode = "es":  exploring starts. (X0, A0) uniform over the feasible pairs, then the
                  current deterministic policy.
    mode = "eps": on-policy epsilon-greedy control. Every episode starts at x0 and every
                  action (the first one included) is drawn from the current eps-greedy policy.
    After each episode the sample means q-hat of the visited pairs are updated with the
    discounted return from their first visit, and the greedy portfolio is recomputed at
    the visited wealth levels only. Returns the checkpoint records and the final state.
    """
    rng = np.random.default_rng(seed)
    q = [[0.0] * N_ACTIONS for _ in range(M_STATES)]         # q-hat_0 = 0
    count = [[0] * N_ACTIONS for _ in range(M_STATES)]       # number of first visits
    greedy = [NAMES.index(INITIAL_PORTFOLIO)] * M_STATES     # g_0(x)
    outcome, u1, u2 = draw_block(rng)
    pos = 0
    records, total_weeks = [], 0
    checkpoint_set = set(checkpoints)
    n_pairs = len(PAIRS)

    for n in range(1, n_episodes + 1):
        if pos == BLOCK:
            outcome, u1, u2 = draw_block(rng)
            pos = 0
        if mode == "es":
            s, a = PAIRS[int(u1[pos] * n_pairs)]             # exploring start (X0, A0)
        else:
            s, a = S0, -1
        states, actions, rewards = [], [], []
        while True:                                          # simulate one episode to exit
            if pos == BLOCK:
                outcome, u1, u2 = draw_block(rng)
                pos = 0
            if mode == "es":
                if states:                                   # after the first week: current policy
                    a = greedy[s]
            elif u1[pos] < eps:                              # explore: uniform over A(x)
                feasible = FEAS_LIST[s]
                a = feasible[int(u2[pos] * len(feasible))]
            else:
                a = greedy[s]
            o = outcome[pos]                                 # this week's sampled up/down pattern
            pos += 1
            states.append(s)
            actions.append(a)
            rewards.append(reward[s][a][o])
            s = nxt[s][a][o]
            if s >= M_STATES:                                # Low or High: the episode ends
                break
        T = len(states)
        total_weeks += T

        # ---- first-visit flags, decided in forward time
        seen, first = set(), [False] * T
        for t in range(T):
            key = states[t] * N_ACTIONS + actions[t]
            if key not in seen:
                seen.add(key)
                first[t] = True
        # ---- returns by the backward recursion G <- R_{t+1} + gamma G, sample-mean update
        G = 0.0
        for t in range(T - 1, -1, -1):
            G = rewards[t] + GAMMA * G
            if first[t]:
                s_t, a_t = states[t], actions[t]
                count[s_t][a_t] += 1
                q[s_t][a_t] += (G - q[s_t][a_t]) / count[s_t][a_t]
        # ---- improvement at the visited wealth levels (unvisited ones keep their portfolio)
        for s_t in set(states):
            best, best_q = -1, -1.0
            for a_t in FEAS_LIST[s_t]:
                if q[s_t][a_t] > best_q:                     # strict: first in MENU wins a tie
                    best, best_q = a_t, q[s_t][a_t]
            greedy[s_t] = best

        if n in checkpoint_set:                              # evaluate the frozen policy pi_n
            g = np.array(greedy)
            pi = greedy_matrix(g) if mode == "es" else eps_greedy_matrix(g, eps)
            gap = v_star[S0] - evaluate(R, P, pi)[S0]
            records.append((n, gap, NAMES[greedy[S0]]))
            print("    n = %7d   gap = %.5f   g_n(x0) = %s" % (n, gap, NAMES[greedy[S0]]), flush=True)

    min_visits = min(count[s][a] for s, a in PAIRS)
    return {"records": records, "greedy": np.array(greedy), "mean_weeks": total_weeks / n_episodes,
            "min_visits": min_visits, "q": np.array(q), "count": np.array(count)}


# ---------------------------------------------------------------- fresh test episodes (Table 2)
def test_policy(pi, seed, nxt_table, n_test=N_TEST):
    """Simulate n_test fresh episodes from x0 under policy pi[s, a] with sampled returns.

    Returns (fraction of lower exits, fraction of upper exits, mean weeks to exit).
    """
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(pi, axis=1)
    cdf[:, -1] = 1.0
    state = np.full(n_test, S0)
    weeks = np.zeros(n_test, dtype=np.int64)
    exit_state = np.zeros(n_test, dtype=np.int64)
    alive = np.arange(n_test)
    while alive.size:
        s = state[alive]
        a = (rng.random(alive.size)[:, None] > cdf[s]).sum(axis=1)       # action drawn from pi(. | x)
        ups = rng.random((alive.size, D_STOCKS)) < P_UP                   # sampled weekly returns
        t = nxt_table[s, a, ups @ BIT_WEIGHTS]
        weeks[alive] += 1
        done = t >= M_STATES
        exit_state[alive[done]] = t[done]
        state[alive[~done]] = t[~done]
        alive = alive[~done]
    return np.mean(exit_state == LOW), np.mean(exit_state == HIGH), weeks.mean()


def show_figure():
    """Open the figure in a window (or in the IDE's plot panel) after it has been saved.

    Skipped with --no-show, and on machines without a display, where matplotlib
    falls back to a file-only backend.
    """
    file_only = {"agg", "pdf", "ps", "svg", "cairo", "template"}
    if "--no-show" in sys.argv or plt.get_backend().lower() in file_only:
        return
    print("Showing Figure 3 -- close the figure window to finish.")
    plt.show()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "figures"), exist_ok=True)
    os.makedirs(os.path.join(here, "results"), exist_ok=True)
    start = time.time()

    R, P = build_model()
    reward, nxt = build_simulator()
    v_star, pi_star = policy_iteration(R, P)
    print("Benchmark from policy iteration: v*(x0) = %.6f, optimal portfolio at x0: %s"
          % (v_star[S0], NAMES[pi_star[S0]]))

    runs = [("Exploring starts", "es", 0.0, SEED_ES)]
    runs += [("eps-greedy, eps = %g" % e, "eps", e, sd) for e, sd in zip(EPSILONS, SEED_EPS)]
    results = []
    for label, mode, eps, seed in runs:
        print("Training: %s (seed %d, %d episodes)" % (label, seed, N_EPISODES), flush=True)
        results.append(train(mode, eps, seed, reward, nxt, R, P, v_star))

    lines = []
    lines.append("Task 3: first-visit Monte Carlo control")
    lines.append("Benchmark (policy iteration): v*(x0) = %.6f, optimal portfolio at x0: %s"
                 % (v_star[S0], NAMES[pi_star[S0]]))
    lines.append("  mean weeks to exit from x0 under the optimal policy (known law): %.1f"
                 % exit_statistics(P, greedy_matrix(np.array(pi_star)))[2])
    g0 = np.array([NAMES.index(INITIAL_PORTFOLIO)] * M_STATES)
    untrained = [greedy_matrix(g0)] + [eps_greedy_matrix(g0, e) for e in EPSILONS]
    lines.append("  gap of the three untrained policies (n = 0): "
                 + ", ".join("%.5f" % (v_star[S0] - evaluate(R, P, pi)[S0]) for pi in untrained))
    lines.append("Settings: q-hat_0 = 0; initial greedy portfolio %s at every wealth level; ties -> first in menu"
                 % INITIAL_PORTFOLIO)
    lines.append("  exploring starts: (X0, A0) uniform over the %d feasible pairs, seed %d" % (len(PAIRS), SEED_ES))
    lines.append("  eps-greedy: start at x0 = %g, eps = %s, seeds %s" % (X0, EPSILONS, SEED_EPS))
    lines.append("  training budget: %d episodes per run; checkpoints %s" % (N_EPISODES, CHECKPOINTS))
    lines.append("")
    lines.append("Figure 3 data: optimality gap v*(x0) - v_{pi_n}(x0) and greedy portfolio g_n(x0)")
    lines.append("  %9s" % "n" + "".join("   %-26s" % label for label, _, _, _ in runs))
    for i, n in enumerate(CHECKPOINTS):
        lines.append("  %9d" % n + "".join("   %.5f  %-17s" % (res["records"][i][1], res["records"][i][2])
                                           for res in results))
    lines.append("  (exploring starts is evaluated with its greedy policy; eps-greedy keeps its exploration)")
    lines.append("")
    lines.append("Training statistics")
    for (label, _, _, _), res in zip(runs, results):
        agree = int(np.sum(res["greedy"] == pi_star))
        lines.append("  %-22s mean episode length %.1f weeks; fewest first visits of a pair %d; "
                     "final greedy portfolio equals the optimal one at %d of %d wealth levels"
                     % (label, res["mean_weeks"], res["min_visits"], agree, M_STATES))
    lines.append("")
    lines.append("Final greedy portfolios g_N(x)")
    lines.append("  wealth   optimal    " + "   ".join("%-22s" % label for label, _, _, _ in runs))
    for s in range(M_STATES):
        lines.append("  %6g   %-8s   " % (GRID[s], NAMES[pi_star[s]])
                     + "   ".join("%-22s" % NAMES[res["greedy"][s]] for res in results))

    # ---- Table 2: fresh test episodes from x0, equal numbers for every final policy
    nxt_table = np.full((M_STATES, N_ACTIONS, 2 ** D_STOCKS), -1)
    for s in range(M_STATES):
        for a in FEAS_LIST[s]:
            nxt_table[s, a] = nxt[s][a]
    lines.append("")
    lines.append("Table 2: exit outcomes from x0 (N = %d fresh episodes per final policy, seed %d)"
                 % (N_TEST, SEED_TEST))
    lines.append("  %-34s %-18s %-18s %s" % ("policy", "fraction Y_tau<L", "fraction Y_tau>=H", "mean tau (weeks)"))
    exact_lines = []
    for (label, mode, eps, _), res in zip(runs, results):
        pi = greedy_matrix(res["greedy"]) if mode == "es" else eps_greedy_matrix(res["greedy"], eps)
        name = "Greedy after exploring starts" if mode == "es" else label
        low, high, tau = test_policy(pi, SEED_TEST, nxt_table)
        lines.append("  %-34s %-18.4f %-18.4f %.2f" % (name, low, high, tau))
        e_low, e_high, e_tau = exit_statistics(P, pi)
        exact_lines.append("  %-34s %-18.4f %-18.4f %.2f" % (name, e_low, e_high, e_tau))
    lines.append("For reference, the same quantities computed exactly from the known law:")
    lines.extend(exact_lines)
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(here, "results", "task3.txt"), "w") as f:
        f.write(text + "\n")

    # ---- Figure 3: optimality gap against training episodes
    colors = ["#257de0", "#f47230", "#00b894"]
    markers = ["o", "s", "^"]
    labels = ["Exploring starts (greedy policy)"] + [r"$\varepsilon$-greedy, $\varepsilon=%g$" % e for e in EPSILONS]
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    for res, color, marker, label in zip(results, colors, markers, labels):
        n = [r[0] for r in res["records"]]
        gap = [r[1] for r in res["records"]]
        ax.plot(n, gap, color=color, linewidth=2, marker=marker, markersize=6.5,
                markeredgecolor="white", markeredgewidth=1.2, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.05, 0.1, 0.2]))   # plain decimal labels
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "%g" % value))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("training episodes $n$")
    ax.set_ylabel(r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.grid(True, which="major", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right", handlelength=2.4, borderaxespad=0.0)
    fig.tight_layout()
    out = os.path.join(here, "figures", "exploration_sensitivity.pdf")
    fig.savefig(out)                                   # the file used in the report
    fig.savefig(out[:-4] + ".png", dpi=200)            # same figure, easy to open anywhere
    print("\nFigure 3 saved to %s (and .png)" % out)
    print("Total running time: %.0f seconds" % (time.time() - start))
    show_figure()


if __name__ == "__main__":
    main()
