"""MH6832 Assignment 1 -- common setup (master copy).

This file is the single master copy of the market, the wealth grid, the
portfolio menu and the transition model. The block between the two marker
lines below is pasted unchanged into task1_value_iteration.py,
task2_policy_iteration.py and task3_monte_carlo.py, so that every task file
runs on its own.

Run `python common.py` to print a summary of the setup and to check every
condition required by the assignment brief.
"""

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


def check_requirements():
    """Print the setup and assert every condition stated in the assignment brief."""
    ups = np.array(list(itertools.product([0, 1], repeat=D_STOCKS)))
    returns = np.where(ups == 1, R_UP, R_DOWN)
    prob = np.prod(np.where(ups == 1, P_UP, 1.0 - P_UP), axis=1)
    pnl = portfolio_pnl(returns)
    mean = prob @ pnl
    var = prob @ pnl ** 2 - mean ** 2

    assert D_STOCKS >= 10
    assert np.all(R_UP > 0) and np.all((R_DOWN > -1) & (R_DOWN < 0))
    assert np.all((P_UP > 0) & (P_UP < 1)) and len(set(P_UP.tolist())) == D_STOCKS
    assert 0 < L < X0 < H and GRID[0] == L and GRID[-1] < H and X0 in GRID
    assert np.all(ACTIONS >= 0) and np.all(COST > 0) and COST.min() <= L
    assert abs(prob.sum() - 1.0) < 1e-12
    assert np.all(pnl.min(axis=0) < 0)          # an all-down week loses money for every portfolio

    R, P = build_model()
    assert np.allclose(P.sum(axis=2)[FEASIBLE], 1.0, atol=1e-12)

    print("Stocks (r_up, r_down, p_up, mean weekly return):")
    for i in range(D_STOCKS):
        mu = P_UP[i] * R_UP[i] + (1 - P_UP[i]) * R_DOWN[i]
        print("  stock %2d: %+.2f  %+.2f  p=%.2f  mean=%+.4f" % (i + 1, R_UP[i], R_DOWN[i], P_UP[i], mu))
    print("Grid: L=%g, x0=%g, H=%g, step=%g, m=%d wealth levels" % (L, X0, H, STEP, M_STATES))
    print("alpha=%g, gamma=%g, feasible (x, a) pairs=%d" % (ALPHA, GAMMA, int(FEASIBLE.sum())))
    print("Portfolios (cost b(a), E[a.Z], Var[a.Z], sd):")
    for a in range(N_ACTIONS):
        print("  %-7s cost=%5.0f  mean=%.4f  var=%8.4f  sd=%.4f"
              % (NAMES[a], COST[a], mean[a], var[a], np.sqrt(var[a])))

    hi, lo = NAMES.index("Gro100"), NAMES.index("Def50")
    assert FEASIBLE[S0, hi] and FEASIBLE[S0, lo] and mean[hi] > mean[lo] and var[hi] > var[lo]
    print("Non-trivial menu: Gro100 has higher mean AND higher variance than Def50 at x0.")

    # High must be reachable from x0 with positive probability under some policy:
    # forward search over states reachable with any feasible action.
    reach, frontier = {S0}, [S0]
    while frontier:
        s = frontier.pop()
        for a in range(N_ACTIONS):
            if FEASIBLE[s, a]:
                for t in np.nonzero(P[s, a] > 0)[0]:
                    if t not in reach:
                        reach.add(int(t))
                        if t < M_STATES:
                            frontier.append(int(t))
    assert HIGH in reach and LOW in reach
    print("High and Low are both reachable from x0. All requirements hold.")


if __name__ == "__main__":
    check_requirements()
