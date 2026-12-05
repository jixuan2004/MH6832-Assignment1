# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Code for the three tasks of the assignment. Each task is one Python file that
runs on its own, prints its numbers, and writes the figure and the table values
used in the report.

| Task | File | What it does | Report items it reproduces |
|---|---|---|---|
| 1 | `task1_value_iteration.py` | Value iteration from `v_0 = 0` under the known market law | Figure 1 (and the final value and portfolio in its caption) |
| 2 | `task2_policy_iteration.py` | Policy iteration with exact policy evaluation, compared with value iteration | Figure 2, Table 1 |
| 3 | `task3_monte_carlo.py` | First-visit Monte Carlo control: exploring starts, and on-policy ε-greedy with ε = 0.05 and ε = 0.2 | Figure 3, Table 2 |

## Requirements

- Python 3.9 or newer
- `numpy` and `matplotlib` (nothing else)

Tested in three environments, which all print identical numbers:
Python 3.9 with numpy 2.0.2 and matplotlib 3.9.4, and Python 3.13 and 3.14
with numpy 2.5.5 and matplotlib 3.11.2.

## Setup

Download or clone this repository, open a terminal in its folder, and install
the two packages:

```bash
pip install -r requirements.txt
```

No other setup is needed: there is no data to download, and the scripts find
their own folder, so they can be started from any working directory.

## Reproducing the results

Run one command per task (if your system uses `python3` instead of `python`,
replace the first word):

```bash
python task1_value_iteration.py
```

```bash
python task2_policy_iteration.py
```

```bash
python task3_monte_carlo.py
```

Each script

1. prints its results in the terminal,
2. writes the same text to `results/taskN.txt`,
3. writes the figure to `figures/` as a PDF (the file used in the report) and as a PNG,
4. opens the figure in a window. **Close the window to end the program.**

Add `--no-show` to skip step 4, for example `python task1_value_iteration.py --no-show`.
On a machine without a display the window is skipped automatically.

| Task | Running time | Figure written | Text written |
|---|---|---|---|
| 1 | about 1 second | `figures/value_iteration.pdf` / `.png` | `results/task1.txt` |
| 2 | about 1 second | `figures/policy_iteration.pdf` / `.png` | `results/task2.txt` |
| 3 | 30 to 40 seconds | `figures/exploration_sensitivity.pdf` / `.png` | `results/task3.txt` |

The `figures/` and `results/` folders in this repository already contain the
output of these commands; running a script overwrites its files with identical
content.

## What you should see

**Task 1** — the last lines printed before the wealth table:

```
Sweeps until stop: 206
Final value v(x0 = 100) = 7.434185
Greedy portfolio at x0: Gro100
```

Figure 1 rises from 0 and flattens at 7.4342.

**Task 2** — Figure 2 data and Table 1:

```
  j=0   7.174975   13
  j=1   7.418165   2
  j=2   7.432982   1
  j=3   7.434185   0

  wealth   initial (pi_0)   after 1st improvement (pi_1)   final (pi_3)
      50   Def50            One50                          One50
      60   Def50            Def50                          Def50
      80   Def50            Def50                          One50
     100   Def50            Gro100                         Gro100
     140   Def50            Bal100                         Bal100
     145   Def50            Def50                          Def50
```

**Task 3** — one progress line per checkpoint while training, then Figure 3 data and Table 2:

```
          n   Exploring starts             eps-greedy, eps = 0.05       eps-greedy, eps = 0.2
        100   0.26571  One50               0.23595  Two100              0.24516  Bal100
     300000   0.01438  Gro100              0.02800  Gro100              0.06504  Gro100

  policy                             fraction Y_tau<L   fraction Y_tau>=H  mean tau (weeks)
  Greedy after exploring starts      1.0000             0.0000             145.84
  eps-greedy, eps = 0.05             0.9790             0.0209             108.53
  eps-greedy, eps = 0.2              0.9611             0.0389             84.74
```

(Only the first and last of the eight checkpoint rows are shown here.) The
report's Table 2 uses the first and the third policy.

Task 3 is random but fully seeded: training seeds 6832 (exploring starts),
6833 (ε = 0.05) and 6834 (ε = 0.2), test seed 6835. The seeds are constants at
the top of `task3_monte_carlo.py`, so every run gives the same numbers.

## Model in one paragraph

Ten stocks; each week stock *i* returns `R_UP[i]` with probability `P_UP[i]`
and `R_DOWN[i]` otherwise, independently. Wealth lives on the grid
50, 55, …, 145 (`L = 50`, `x0 = 100`, `H = 150`); next week's wealth is rounded
down to the grid, and the episode ends when it falls below `L` or reaches `H`.
Each week the investor picks one of seven portfolios (`Def50`, `Bal50`,
`Gro50`, `One50`, `Bal100`, `Gro100`, `Two100`; the number is the dollar amount
invested, the rest stays in cash) and receives the reward
`1 - exp(-0.015 * y)` of the wealth `y` before rounding, discounted with
`γ = 0.9`. All of these constants are at the top of every task file.

## Files

```
task1_value_iteration.py    Task 1
task2_policy_iteration.py   Task 2
task3_monte_carlo.py        Task 3
common.py                   master copy of the shared setup (market, grid, menu, transition model)
requirements.txt            numpy, matplotlib
figures/                    the three figures (PDF and PNG)
results/                    the printed results of the three tasks
```

The task files do **not** import `common.py`. Each one contains its own copy
of the setup, between the lines `# ===== COMMON SETUP: BEGIN =====` and
`# ===== COMMON SETUP: END =====`, so a single task file can be run alone.
`common.py` only exists so that the setup is edited in one place. One optional
command:

```bash
python common.py
```

prints the market, grid and menu and checks every condition of the assignment
brief.
