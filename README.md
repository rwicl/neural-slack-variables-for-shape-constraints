# Neural Slack Variables for Shape Constraints

Code for the paper *Neural Slack Variables for Shape Constraints*.

## Installation

```bash
uv sync
```

## Experiments

Each command runs one experiment of the paper and writes its results to `outputs/` next to the script.
The convex and implied volatility experiments run on MPS; on other machines, append `'overrides=["device=cpu"]'` to the command.

Monotone regression:

```bash
uv run experiments/monotone/table/experiment.py
uv run experiments/monotone/table/experiment.py --config-name config_siren
uv run experiments/monotone/table/experiment.py --config-name config_siren_resampled
uv run experiments/monotone/drift/experiment.py
uv run experiments/monotone/slack_selection/experiment.py
uv run experiments/monotone/loss_geometry/experiment.py
uv run experiments/monotone/ema_sweep/experiment.py
uv run experiments/monotone/fresh_seeds/experiment.py
```

Convex regression:

```bash
uv run experiments/convex_nd/compare_methods/experiment.py
```

Barrier certificate:

```bash
uv run experiments/barrier/slack_selection/experiment.py
uv run experiments/barrier/trajectory/experiment.py
```

Implied volatility surfaces, on OptionMetrics data from WRDS (fill in `.env` as in `.env.example`; the first command downloads the data once):

```bash
uv run experiments/vol_autodec/download.py
uv run experiments/vol_autodec/method_comparison/experiment.py
```

## Fixes

- Fixed plotting $s$ without its margin (`experiments/monotone/table/comparison.py`).
- Fixed plotting the hinge loss weighted by $\rho$ (`experiments/monotone/table/dynamics.py`).
