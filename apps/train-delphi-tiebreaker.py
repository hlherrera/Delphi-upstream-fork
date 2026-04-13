import os
from dataclasses import dataclass, field
from typing import Iterable

import numpy
import torch
from omegaconf import OmegaConf

from delphi import distributed
from delphi.data.ukb import UKBDataset

from delphi.experiment import BaseTrainer, TrainBaseConfig, move_batch_to_device
from delphi.model import Delphi2M, Delphi2MConfig
from delphi.model.tiebreaker import TieBreaker

LIFESTYLE = [
    "bmi_low",
    "bmi_mid",
    "bmi_high",
    "smoking_low",
    "smoking_mid",
    "smoking_high",
    "alcohol_low",
    "alcohol_mid",
    "alcohol_high",
]

SEX = ["female", "male"]

NO_EVENT_TOKEN = 1
DEATH_TOKEN = 1269



@dataclass
class TrainConfig(TrainBaseConfig):
    train_subject_list: str = "participants/train_fold.bin"
    val_subject_list: str = "participants/val_fold.bin"
    seed: int = 42
    no_event_interval: None | float = 5.0 * 365.25
    no_event_mode: str = "legacy-random"
    exclude_lifestyle: bool = False
    augment_lifestyle: bool = False
    break_clusters: bool = False
    additional_dx_token: bool = True
    crop_mode: str = "left"

    time_reassign_mode: str = "deterministic"  # sampling|deterministic|uniform|random|original|dx_only|autoregressive_sam|autoregressive_det
    diagnostics: bool = False                  # if True, TieBreaker returns diagnostics dict

    model: Delphi2MConfig = field(
        default_factory=lambda: Delphi2MConfig(
            block_size=None,
            loss="homo_poisson",
        )
    )

    def __post_init__(self):
        if "cluster" in self.model.loss:
            assert not self.break_clusters
        if self.additional_dx_token:
            self.model.vocab_size = 1271
            self.model.dx_token = 1270
            self.model.self_terminate_except = [1, 1270]
        elif self.break_clusters:
            raise ValueError(
                "break_clusters=True with additional_dx_token=False is not supported."
            )
        if self.time_reassign_mode == "original":
            if not self.break_clusters and not self.model.mask_ties:
                raise ValueError(
                    "time_reassign_mode='original' with break_clusters=False "
                    "requires model.mask_ties=True to handle tied timestamps."
                )
        if self.time_reassign_mode == "dx_only":
            if not self.model.mask_ties:
                raise ValueError(
                    "time_reassign_mode='dx_only' requires model.mask_ties=True."
                )
            if not self.break_clusters:
                raise ValueError(
                    "time_reassign_mode='dx_only' requires break_clusters=True."
                )
        else:
            if self.break_clusters and self.model.mask_ties:
                raise ValueError(
                    f"time_reassign_mode={self.time_reassign_mode!r} reassigns times "
                    f"so mask_ties should be False when break_clusters=True."
                )
        
class TPPTrainer(BaseTrainer):
    """
    Extends BaseTrainer with TieBreaker-based dissolved-cluster time reassignment.
    """

    def __init__(
        self,
        *args,
        time_reassign_mode: str = "deterministic",
        diagnostics: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.synthetic_rng = torch.Generator(device=self.device)
        self.synthetic_rng.manual_seed(self.cfg.seed)

        dx_token = getattr(self.raw_model.config, "dx_token", None)

        needs_model = time_reassign_mode in {"sampling", "deterministic", "autoregressive_sam", "autoregressive_det"}
        tb_model = self.raw_model if needs_model else None

        self.tiebreaker = TieBreaker(
            mode=time_reassign_mode,
            model=tb_model,
            dx_token=dx_token,
            diagnostics=diagnostics,
            generator=self.synthetic_rng,
        )

    def mini_step(self, batch_data: Iterable, *args, **kwargs) -> dict[str, torch.Tensor]:
        batch_data = move_batch_to_device(args=batch_data, device=self.device)
        idx, age, targets, targets_age = batch_data

        dx_token = getattr(self.raw_model.config, "dx_token", None)

        if dx_token is None:
            with self.ctx:
                _, loss, _ = self.model(idx, age, targets, targets_age)
            return loss

        full_idx = torch.cat([idx, targets[:, [-1]]], dim=1)
        full_age = torch.cat([age, targets_age[:, [-1]]], dim=1)

        whitelist = getattr(self.raw_model.config, "whitelist", None)

        full_idx, full_age, out = self.tiebreaker(full_idx, full_age, whitelist=whitelist)

        idx = full_idx[:, :-1]
        age = full_age[:, :-1]
        targets = full_idx[:, 1:]
        targets_age = full_age[:, 1:]

        with self.ctx:
            outputs, loss, _ = self.model(idx, age, targets, targets_age)

        if isinstance(out, dict):
            loss.update(out)

        return loss


def experiment(cfg: TrainConfig):
    if cfg.additional_dx_token:
        assert cfg.break_clusters, "additional_dx_token=True requires break_clusters=True"

    print(f"CUDA available: {torch.cuda.is_available()}")
    print(
        f"Environment vars: RANK={os.environ.get('RANK')}, "
        f"WORLD_SIZE={os.environ.get('WORLD_SIZE')}"
    )
    backend = distributed.make_backend_from_args(cfg)

    data_args = {
        "seed": cfg.seed,
        "no_event_interval": cfg.no_event_interval,
        "no_event_mode": cfg.no_event_mode,
        "block_size": cfg.model.block_size,
        "break_clusters": cfg.break_clusters,
        "additional_dx_token": cfg.additional_dx_token,
        "crop_mode": cfg.crop_mode,
        "exclude": cfg.exclude_lifestyle,
        "time_reassign_mode": cfg.time_reassign_mode,
    }
    train_ds = UKBDataset(
        **data_args,
        perturb=cfg.augment_lifestyle,
        subject_list=cfg.train_subject_list,
        deterministic=False,
    )
    val_ds = UKBDataset(
        **data_args,
        perturb=False,
        subject_list=cfg.val_subject_list,
        deterministic=True,
    )

    cfg.model.whitelist = numpy.concatenate(
        (
            numpy.array([NO_EVENT_TOKEN]),
            numpy.array([DEATH_TOKEN]),
            train_ds.sex_tokens,
            train_ds.lifestyle_tokens,
        )
    ).tolist()

    if cfg.init_from == "scratch":
        model = Delphi2M(cfg.model)
    else:
        raise NotImplementedError

    cfg.log.wandb_project = cfg.ckpt_dir
    trainer = TPPTrainer(
        cfg=cfg,
        backend=backend,
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        time_reassign_mode=cfg.time_reassign_mode,
        diagnostics=cfg.diagnostics,
    )

    trainer.train()
    backend.finalize()


def main():
    default_cfg = OmegaConf.structured(TrainConfig())
    cli_args = OmegaConf.from_cli()
    if hasattr(cli_args, "config"):
        file_cfg = OmegaConf.load(cli_args.config)
        del cli_args.config
    else:
        file_cfg = default_cfg

    cfg = OmegaConf.merge(default_cfg, file_cfg, cli_args)
    cfg = OmegaConf.to_object(cfg)
    experiment(cfg)


if __name__ == "__main__":
    main()