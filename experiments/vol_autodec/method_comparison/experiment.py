"""Compare constraint methods on volatility surfaces: train, evaluate, calibrate, tabulate."""

from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments import sweep
from experiments.vol_autodec.method_comparison.evaluate import evaluate
from experiments.vol_autodec.method_comparison.regenerate import regenerate

RUN_SCRIPT = Path(__file__).resolve().parents[1] / "run.py"


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    runs = OmegaConf.to_container(cfg.runs, resolve=True)
    seeds = "seed=" + ",".join(str(s) for s in cfg.seeds)
    sweep.launch(RUN_SCRIPT, Path(__file__).resolve().parent / "run_configs", [RUN_SCRIPT.parent / "conf"], runs, seeds, list(cfg.overrides), output_dir, cfg.n_jobs)
    evaluate(cfg, list(sweep.collect(output_dir)["run_dir"]))
    (output_dir / "sources.yaml").write_text("[.]\n")
    regenerate(output_dir)


if __name__ == "__main__":
    import os

    from dotenv import load_dotenv

    os.chdir(Path(__file__).resolve().parent)
    load_dotenv()
    main()
