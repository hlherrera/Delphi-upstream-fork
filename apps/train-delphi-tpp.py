import os
from dataclasses import dataclass, field
import numpy
import torch
from omegaconf import OmegaConf

from delphi import distributed
from delphi.data.ukb import UKBDataset
from delphi.experiment import BaseTrainer, TrainBaseConfig
from delphi.model import Delphi2M, Delphi2MConfig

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
    time_reassign_mode: str = "deterministic"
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
                "break_clusters=True with additional_dx_token=False is not supported. "
                "Without a dedicated dx_token, every no_event token (id=1) would be "
                "treated as a cluster boundary, fragmenting the timeline into tiny "
                "intervals and producing nonsensical time reassignments. "
                "Set additional_dx_token=True to use a proper sentinel token.")
        

def experiment(cfg: TrainConfig):
    if cfg.additional_dx_token:
        assert cfg.break_clusters, \
            "additional_dx_token=True requires break_clusters=True"
        
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(
        f"Environment vars: RANK={os.environ.get('RANK')}, WORLD_SIZE={os.environ.get('WORLD_SIZE')}"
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

    # Set whitelist from dataset tokenizer (matching dissolve_clusters)
    cfg.model.whitelist = numpy.concatenate((
        numpy.array([NO_EVENT_TOKEN]),
        numpy.array([DEATH_TOKEN]),
        train_ds.sex_tokens,
        train_ds.lifestyle_tokens,
    )).tolist()
    
    if cfg.init_from == "scratch":
        model = Delphi2M(cfg.model)
    else:
        raise NotImplementedError
    

    cfg.log.wandb_project = cfg.ckpt_dir
    trainer = BaseTrainer(
        cfg=cfg,
        backend=backend,
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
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
    # convert structured config back to underlying dataclass
    cfg = OmegaConf.to_object(cfg)

    experiment(cfg)  # type: ignore


if __name__ == "__main__":
    main()
