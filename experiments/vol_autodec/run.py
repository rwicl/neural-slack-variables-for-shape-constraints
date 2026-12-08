"""Train one volatility autodecoder under a constraint method."""

import logging
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.vol_autodec.data import Collator, build_datasets, slice_times, tagged
from experiments.vol_autodec.model import Asyren, AutoDecoder
from experiments.vol_autodec.problem import VolProblem
from experiments.vol_autodec.train import save, train
from nsv.method import build_method
from nsv.train import cosine_from
from nsv.nn.fnn import PositiveOutput

log = logging.getLogger(__name__)

OmegaConf.register_new_resolver("run_subdir", lambda dirname, seed: f"{dirname}/seed_{seed}" if dirname else f"seed_{seed}")


def build_model(cfg: DictConfig, datasets: dict) -> AutoDecoder:
    m = OmegaConf.to_container(cfg.model)
    times = {key: slice_times(dataset, m["max_slices"]) for key, dataset in datasets.items()}
    return AutoDecoder(times, m["max_slices"], m["latent_channels"], m["init_alpha"], m["transformer"], m["vol"], m["gp_prior"])


def build_aux(cfg: DictConfig, key: str) -> Asyren:
    """Two channel slack (positive output) or multiplier (raw output) decoder from ``cfg[key]``."""
    options = OmegaConf.to_container(cfg[key])
    raw_init = options.pop("raw_init")
    output = PositiveOutput(options.pop("output")) if key == "slack" else None
    net = Asyren(cfg.model.latent_channels, 2, output=output, **options)
    if raw_init is not None:
        net.init_output(raw_init)
    return net


def build(cfg: DictConfig):
    """Build datasets, model and method; the model, then the auxiliary net are drawn from ``seed``."""
    datasets = build_datasets(cfg.data_dir, OmegaConf.to_container(cfg.datasets), **cfg.domain, reflect=cfg.reflect)
    torch.manual_seed(cfg.seed)
    model = build_model(cfg, datasets).to(cfg.device)
    problem = VolProblem(cfg.points.size, tuple(cfg.points.k_range), cfg.spread_beta)
    options = OmegaConf.to_container(cfg.method, resolve=True)
    for key, name in (("slack", "slack_net"), ("multiplier", "multiplier_net")):
        if key in cfg:
            options[name] = build_aux(cfg, key).to(cfg.device)
    return datasets, model, problem, build_method(model, problem, **options)


@hydra.main(version_base=None, config_path="conf", config_name="base")
def main(cfg: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    datasets, model, problem, method = build(cfg)
    groups = model.param_groups()
    lr = cfg.train.lr
    param_groups = [{"params": groups[k], "lr": lr[k]} for k in ("transformer", "decoder", "codes", "gp")]
    param_groups += method.param_groups()
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.0)
    phase_optimizers = [getattr(method, key) for key in ("dual_opt", "target_opt") if hasattr(method, key)]
    save(model, method, output_dir / "checkpoints" / "epoch_0000")
    train(
        model,
        method,
        problem,
        tagged(datasets),
        Collator(cfg.model.max_slices, cfg.k_bucket),
        optimizer,
        [cosine_from(o, cfg.train.num_epochs, **cfg.scheduler) for o in [optimizer, *phase_optimizers]],
        cfg.train.num_epochs,
        cfg.train.batch_size,
        cfg.beta,
        cfg.train.clip_grad_norm,
        torch.Generator().manual_seed(cfg.seed) if cfg.points.randomize else None,
        cfg.device,
        output_dir,
        cfg.train.checkpoint_every,
    )


if __name__ == "__main__":
    import os

    os.chdir(Path(__file__).resolve().parent)
    from dotenv import load_dotenv

    load_dotenv()
    main()
