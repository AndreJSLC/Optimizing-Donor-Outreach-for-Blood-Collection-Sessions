# Optimizing Donor Outreach for Blood Collection Sessions

Companion code and supplementary benchmark metadata for the paper:

**Optimizing Donor Outreach for Blood Collection Sessions: A Scalable Decision Support Framework**
([arXiv:2603.29643](https://arxiv.org/abs/2603.29643))

<p align="center">
  <img src="images/intro.png" alt="Strategic donor outreach framework enabled by mixed-integer linear programming" width="95%">
</p>

> [!NOTE]
> This repository is aligned with **v2 of the paper** (revised journal version), including the maximal-clique interval encoding, dominated annual-limit pruning, tightened burden constraints, capped adverse-reaction penalties, and supplementary demand-forecasting benchmark metadata.

> [!TIP]
> **Trading optimality for speed and lower memory (`mip_gap`):** The default `mip_gap=0.001` (0.1%) reproduces the paper's benchmark runs (8 min to 1.8 h and up to 42 GB RAM on full-scale Lisbon instances with 3.6–9.3M donor-session pairs). **Increasing `mip_gap`** (for example, to `0.01` [1%] or `0.02` [2%]), or setting a `time_limit` / `warm_start=True`, yields a slightly less optimal solution while **substantially reducing solve time and helping keep peak RAM lower** by stopping before deep branch-and-bound trees grow (lowering `threads` also reduces memory overhead). On resource-constrained machines or without a Gurobi license, `Optimization/Greedy.py` runs in ~1.5 min and ~5 GB RAM per window with comparable closed-loop demand fulfillment.

## Repository Structure

```
.
├── images/
│   └── intro.png                     # Framework overview figure (Figure 1 in the paper)
├── Objects/
│   ├── Donor.py                      # Donor data model and validated DataFrame loader
│   └── Sessions.py                   # Collection session-window data model and loader
├── Optimization/
│   ├── BILP.py                       # Exact Gurobi MILP/BILP solver (Sections 2.2--2.4)
│   ├── Greedy.py                     # Scarcity-driven greedy heuristic (Algorithm 1, Section 2.3)
│   └── validate_solution.py          # Independent feasibility validator
└── supplementary/
    ├── README.md                     # Mapping to Supplementary Table S1 and Figure S8
    ├── demand_family_results.csv     # Per-family setting counts and 2010--2023 MAPE / >20% error counts
    ├── demand_model_inputs.csv       # Target routes, input features, history grids, and fitting losses
    └── features.json                 # Exact feature column lists for pretrained TabPFN variants
```

## Optimization Models

- **`Optimization/BILP.py` (`solve_with_MILP` / `solve_with_BILP`)**: Exact Gurobi mixed-integer linear programming formulation supporting:
  - Soft demand with continuous unmet-demand slack variables (`soft_demand=True`, default) or hard demand constraints (`soft_demand=False`).
  - Maximal-clique interval-graph encoding of the 60-day minimum inter-donation interval (`gap_formulation="clique"`, default) alongside pairwise encoding (`"pairwise"`).
  - Exact dominated annual-limit pruning (`prune_annual=True`, default), omitting rolling 365-day rows already implied by the 60-day interval constraints.
  - Tightened repeat-invitation burden indicators (`tighten_burden=True`, default) for non-high-frequency donors and capped prior severe adverse-reaction penalties (`flag_rule="cap"`, default).
  - Solver defaults matching the paper: `MIPGap = 0.001` (0.1%), `MIPFocus = 2`, `Threads = 4`.
- **`Optimization/Greedy.py` (`solve_greedy`)**: Solver-free scarcity-driven greedy heuristic (Algorithm 1) sharing the exact medical-eligibility pre-filter, geographic distance evaluation, and feasibility validation with the MILP.

## Requirements & Quick Start

Core dependencies: Python 3.10+, `numpy`, `pandas` (and `gurobipy` with a valid Gurobi license for the exact MILP solver; `tqdm` is optional).

Both solvers include a small synthetic standalone example:

```bash
# Run the scarcity-driven greedy heuristic on the synthetic example (no Gurobi license needed)
python Optimization/Greedy.py

# Run the exact Gurobi MILP on the synthetic example
python Optimization/BILP.py
```

## Data Availability

Registry and hospital consumption records used in the case study belong to the Instituto Português do Sangue e da Transplantação (IPST) and cannot be redistributed publicly; requests for data access should be directed to IPST. The `supplementary/` folder contains only non-sensitive model benchmark scores and feature definitions.
