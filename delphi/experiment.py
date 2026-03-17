import os
import pprint
import random
import sys
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from delphi import distributed
from delphi.env import DELPHI_CKPT_DIR
from delphi.log import TrainLogConfig, TrainLogger
from delphi.model.multimodal import DelphiM4, DelphiM4Config
from delphi.model.transformer import Delphi2M, Delphi2MConfig
from delphi.optim import OptimConfig, configure_optimizers


# Update this function whenever you have a library that needs to be seeded.
def seed_everything(seed):
    """Seed all random generators."""
    random.seed(seed)

    # For numpy:
    # This is for legacy numpy:
    np.random.seed(seed)
    # New code should make a Generator out of the config.seed directly:
    # https://numpy.org/doc/stable/reference/random/generated/numpy.random.seed.html

    # For PyTorch:
    torch.manual_seed(seed)

    # if config.cuda_deterministic:
    #     # Higher (e.g., on CUDA too) reproducibility with deterministic algorithms:
    #     # https://pytorch.org/docs/stable/notes/randomness.html
    #
    #     # Not supported for all operations though:
    #     # https://pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html
    #     if config.cuda_strong_deterministic:
    #         torch.use_deterministic_algorithms(True)
    #
    #     #  A lighter version of the above otherwise as not all algorithms have a deterministic implementation
    #     torch.backends.cudnn.deterministic = True
    #
    #     # torch.backends.cudnn.benchmark = False
    #     os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def move_batch_to_device(args: Iterable, device: str):

    outputs = list()
    for arg in args:
        if isinstance(arg, torch.Tensor):
            outputs.append(arg.to(device))
        elif isinstance(arg, dict):
            outputs.append({k: v.to(device) for k, v in arg.items()})
        else:
            raise NotImplementedError
    return tuple(outputs)


def train_iter(
    seed: int,
    total_size: int,
    batch_size: int,
    world_size: int = 1,
    rank: int = 0,
    step: int = 0,
) -> Iterator[np.ndarray]:

    while True:
        seed_with_offset = seed + step * world_size + rank
        rng = np.random.default_rng(seed_with_offset)
        batch_idx = rng.integers(total_size, size=(batch_size,))
        step += 1

        yield batch_idx


def eval_iter(total_size: int, batch_size: int) -> Iterator[np.ndarray]:

    batch_start_pos = np.arange(0, total_size, batch_size)
    batch_end_pos = batch_start_pos + batch_size
    batch_end_pos[-1] = total_size

    for start, end in zip(batch_start_pos, batch_end_pos):
        yield np.arange(start, end)


@dataclass
class TrainBaseConfig:
    ckpt_dir: str = "debug"
    eval_interval: int = 2000
    eval_iters: int = 200
    eval_only: bool = False  # if True, script exits right after the first eval
    init_from: str = "scratch"
    auto_resume: bool = True

    seed: int = 42
    gradient_accumulation_steps: int = 1  # used to simulate larger batch sizes
    batch_size: int = 128
    # if gradient_accumulation_steps > 1, this is the micro-batch size

    # system
    device: str = "cuda"
    # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
    dtype: str = "float32"
    # 'bfloat16' # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
    compile: bool = False  # use PyTorch 2.0 to compile the model to be faster

    distributed_backend: Optional[str] = None

    optim: OptimConfig = field(default_factory=OptimConfig)

    log: TrainLogConfig = field(default_factory=TrainLogConfig)


class BaseTrainer:

    def __init__(
        self,
        cfg: TrainBaseConfig,
        backend: distributed.backend.DistributedBackend,
        model: torch.nn.Module,
        train_ds: Any,
        val_ds: Any,
    ):
        self.backend = backend
        cfg = self.backend.get_adjusted_args_for_process(cfg)

        self.cfg = cfg
        self.device = cfg.device
        self.device_type = (
            "cuda" if "cuda" in cfg.device else "cpu"
        )  # for later use in torch.autocast
        # note: float16 data type will automatically use a GradScaler
        self.ptdtype = {
            "float32": torch.float32,
            "float64": torch.float64,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[cfg.dtype]
        if self.device_type == "cuda" and self.ptdtype == "float16":
            self.ctx = torch.autocast(device_type=self.device_type, dtype=self.ptdtype)
        else:
            self.ctx = nullcontext()

        self.train_ds = train_ds
        self.val_ds = val_ds
        self.model = model
        self.model.to(self.device)
        self.optimizer, self.scheduler = configure_optimizers(
            model=self.model, cfg=cfg.optim, device_type=self.device_type
        )
        self.scaler = torch.GradScaler(
            device=self.device_type, enabled=(cfg.dtype == "float16")
        )
        run_dir = os.path.normpath(
            os.path.join(DELPHI_CKPT_DIR, cfg.ckpt_dir, cfg.log.run_name)
        )
        ckpt_path = os.path.join(run_dir, "ckpt.pt")
        if os.path.exists(ckpt_path) and cfg.auto_resume:
            ckpt_dict = torch.load(ckpt_path, map_location=torch.device("cpu"))
            self.model.load_state_dict(ckpt_dict["model"])
            self.optimizer.load_state_dict(ckpt_dict["optimizer"])
            self.scheduler.load_state_dict(ckpt_dict["scheduler"])
            self.iter_num = ckpt_dict["iter_num"]
            if self.backend.is_master_process():
                print(
                    f"found and loaded existing checkpoint; starting from iter {self.iter_num}"
                )
        else:
            self.iter_num = 0
        self.model = self.backend.transform_model(self.model)

        # Unwrap DDP/compile to access config and custom methods like prepare_batch.
        # Raw model shares the same weights as self.model — no copy is made.
        self.raw_model = self.model
        if hasattr(self.raw_model, "module"):       # DDP wrapper
            self.raw_model = self.raw_model.module
        if hasattr(self.raw_model, "_orig_mod"):    # torch.compile wrapper
            self.raw_model = self.raw_model._orig_mod
    
        if dist.is_initialized():
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
            print(f"\tinitialized data loader for worker {self.rank}/{self.world_size}")
        else:
            self.world_size = 1
            self.rank = 0
        self.train_iter = train_iter(
            seed=cfg.seed,
            total_size=len(train_ds),
            batch_size=cfg.batch_size,
            world_size=self.world_size,
            rank=self.rank,
            step=self.iter_num,
        )

        self.logger = TrainLogger(
            cfg=cfg.log,
            exp_cfg=asdict(cfg),
            data_cfg=getattr(train_ds, "_init_args", dict()),
            dump_dir=run_dir,
            tokenizer=train_ds.tokenizer,
            model=self.model,  # type: ignore
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            backend=self.backend,
        )

        self.synthetic_rng = torch.Generator(device=self.device)
        self.synthetic_rng.manual_seed(cfg.seed)

    def mini_step(
        self, batch_data: Iterable, *args, **kwargs
    ) -> dict[str, torch.Tensor]:
    
        batch_data = move_batch_to_device(args=batch_data, device=self.device)
    
        if self.raw_model.config.dx_token is not None:
            idx, age, targets, targets_age = batch_data
    
            full_idx = torch.cat([idx, targets[:, [-1]]], dim=1)
            full_age = torch.cat([age, targets_age[:, [-1]]], dim=1)
    
            full_idx, full_age = self.raw_model.prepare_batch(
                full_idx, full_age,
                mode=self.cfg.time_reassign_mode,
                generator=self.synthetic_rng,
            )
    
            idx         = full_idx[:, :-1]
            age         = full_age[:, :-1]
            targets     = full_idx[:, 1:]
            targets_age = full_age[:, 1:]
    
            with torch.no_grad():
                rates = self.raw_model.compute_interval_rates(idx, age)
                info  = self.raw_model.identify_intervals(
                    idx, age,
                    dx_token=self.raw_model.config.dx_token,
                    whitelist = self.raw_model.config.whitelist,
                )
                is_syn         = info["is_synthetic"]
                rate_src       = info["rate_src"]
                delta_t        = targets_age - age
                valid          = (idx != 0) & (targets != 0)
                real_and_valid = valid & ~is_syn
                syn_and_valid  = is_syn & (targets != 0)
    
            with self.ctx:
                _, loss, _ = self.model(idx, age, targets, targets_age)
    
            # ── Scalar diagnostics ──
            loss["diagnostics/rate_mean"]         = rates[idx != 0].mean()
            loss["diagnostics/rate_max"]          = rates[idx != 0].max()
            loss["diagnostics/delta_t_real_mean"] = delta_t[real_and_valid].mean()
    
            if is_syn.any():
                rate_src_3d = rate_src.unsqueeze(-1).expand_as(rates)
                src_rates = torch.gather(rates, 1, rate_src_3d)
                token_rates = torch.gather(
                    src_rates, 2, idx.unsqueeze(-1)
                ).squeeze(-1)
                lam_syn = token_rates[is_syn]
                loss["diagnostics/rate_syn_mean"]   = lam_syn.mean()
                loss["diagnostics/rate_syn_max"]    = lam_syn.max()
                loss["diagnostics/rate_syn_median"] = lam_syn.median()
    
                delta_from_left = age[is_syn] - info["t_left"][is_syn]
                loss["diagnostics/delta_from_left_mean"]   = delta_from_left.mean()
                loss["diagnostics/delta_from_left_median"] = delta_from_left.median()
                loss["diagnostics/delta_from_left_min"]    = delta_from_left.min()

                # ← ADD: fractional position within interval
                t_left_syn  = info["t_left"][is_syn]
                t_right_syn = info["t_right"][is_syn]
                interval_len = (t_right_syn - t_left_syn).clamp(min=1e-12)
                frac_to_right = (t_right_syn - age[is_syn]) / interval_len
                loss["diagnostics/frac_to_right_mean"] = frac_to_right.mean()
                loss["diagnostics/frac_to_right_median"] = frac_to_right.median()
    
                if syn_and_valid.any():
                    delta_t_syn = delta_t[syn_and_valid]
                    loss["diagnostics/delta_t_syn_mean"]       = delta_t_syn.mean()
                    loss["diagnostics/delta_t_syn_median"]     = delta_t_syn.median()
                    loss["diagnostics/delta_t_syn_min"]        = delta_t_syn.min()
                    loss["diagnostics/delta_t_syn_max"]        = delta_t_syn.max()
                    loss["diagnostics/delta_t_syn_zero_count"] = (delta_t_syn == 0).sum().float()
                    loss["diagnostics/delta_t_syn_zero_frac"]  = (delta_t_syn == 0).float().mean()

                    # ── True inter-synthetic gap (syn→syn within same cluster) ──
                    # is_syn and interval_id are defined on idx which has shape (B, L)
                    # delta_t[b, i] = time from position i to position i+1, shape (B, L)
                    # We need: position i is synthetic AND position i+1 is synthetic
                    #   position i   → is_syn[:, :-1],   interval_id[:, :-1]
                    #   position i+1 → is_syn[:, 1:],    interval_id[:, 1:]
                    #   delta_t for this pair → delta_t[:, :-1]
                    #   valid for this pair   → valid[:, :-1]
                    is_syn_src = is_syn[:, :-1]          # (B, L-1)
                    is_syn_tgt = is_syn[:, 1:]           # (B, L-1)
                    interval_id_src = info["interval_id"][:, :-1]
                    interval_id_tgt = info["interval_id"][:, 1:]
                    inter_syn_mask = (
                        is_syn_src & is_syn_tgt
                        & (interval_id_src == interval_id_tgt)
                        & (interval_id_src >= 0)
                        & valid[:, :-1]                   # <-- also trim valid
                    )
                    if inter_syn_mask.any():
                        dt_inter_syn = delta_t[:, :-1][inter_syn_mask]  # <-- also trim delta_t
                        loss["diagnostics/dt_inter_syn_mean"]   = dt_inter_syn.mean()
                        loss["diagnostics/dt_inter_syn_median"] = dt_inter_syn.median()
                        loss["diagnostics/dt_inter_syn_min"]    = dt_inter_syn.min()
                        loss["diagnostics/dt_inter_syn_max"]    = dt_inter_syn.max()
                        loss["diagnostics/dt_inter_syn_count"]  = torch.tensor(dt_inter_syn.numel() * 1.0)
                    else:
                        for key in [
                            "diagnostics/dt_inter_syn_mean", "diagnostics/dt_inter_syn_median",
                            "diagnostics/dt_inter_syn_min", "diagnostics/dt_inter_syn_max",
                            "diagnostics/dt_inter_syn_count",
                        ]:
                            loss[key] = delta_t.new_tensor(float('nan'))

                    zero_mask = delta_t_syn == 0
                    loss["diagnostics/delta_t_syn_zero_count"] = zero_mask.sum().float()
                    loss["diagnostics/delta_t_syn_zero_frac"]  = zero_mask.float().mean()
                
                    if zero_mask.any():
                        # Which positions have zero delta?
                        syn_positions = torch.where(syn_and_valid)
                        zero_b = syn_positions[0][zero_mask]
                        zero_s = syn_positions[1][zero_mask]
                        # What token is at position i and i+1?
                        cur_tokens = idx[zero_b, zero_s]
                        next_tokens = targets[zero_b, zero_s]
                        cur_ages = age[zero_b, zero_s]
                        next_ages = targets_age[zero_b, zero_s]
                        # Log first occurrence for debugging
                        loss["diagnostics/zero_dt_cur_token"]  = cur_tokens[0].float()
                        loss["diagnostics/zero_dt_next_token"] = next_tokens[0].float()
                        loss["diagnostics/zero_dt_cur_age"]    = cur_ages[0]
                        loss["diagnostics/zero_dt_next_age"]   = next_ages[0]
                    else:
                        for key in [
                            "diagnostics/zero_dt_cur_token", "diagnostics/zero_dt_next_token",
                            "diagnostics/zero_dt_cur_age", "diagnostics/zero_dt_cur_age",
                            "diagnostics/zero_dt_next_age"
                        ]:
                            loss[key] = delta_t.new_tensor(float('nan'))
                else:
                    for key in [
                        "diagnostics/delta_t_syn_mean", "diagnostics/delta_t_syn_median",
                        "diagnostics/delta_t_syn_min", "diagnostics/delta_t_syn_max",
                        "diagnostics/delta_t_syn_zero_count", "diagnostics/delta_t_syn_zero_frac", 
                        "diagnostics/dt_inter_syn_mean", "diagnostics/dt_inter_syn_median",
                        "diagnostics/dt_inter_syn_min", "diagnostics/dt_inter_syn_max",
                        "diagnostics/dt_inter_syn_count",
                    ]:
                        loss[key] = delta_t.new_tensor(float('nan'))
            else:
                for key in [
                    "diagnostics/rate_syn_mean", "diagnostics/rate_syn_max",
                    "diagnostics/rate_syn_median",
                    "diagnostics/delta_from_left_mean", "diagnostics/delta_from_left_median",
                    "diagnostics/delta_from_left_min",
                    "diagnostics/delta_t_syn_mean", "diagnostics/delta_t_syn_median",
                    "diagnostics/delta_t_syn_min", "diagnostics/delta_t_syn_max",
                    "diagnostics/delta_t_syn_zero_count", "diagnostics/delta_t_syn_zero_frac", 
                    "diagnostics/dt_inter_syn_mean", "diagnostics/dt_inter_syn_median",
                    "diagnostics/dt_inter_syn_min", "diagnostics/dt_inter_syn_max",
                    "diagnostics/dt_inter_syn_count",
                ]:
                    loss[key] = delta_t.new_tensor(float('nan'))
    
            # ── Tensor diagnostics for wandb heatmaps ──
            # Take first few samples to keep logging lightweight
            N_HEATMAP = min(8, idx.shape[0])
    
            # Rates heatmap: (N_HEATMAP, L) — total rate at each position
            # log-space for better visual dynamic range
            total_rates = torch.logsumexp(rates[:N_HEATMAP], dim=-1)  # (N, L)
            total_rates[idx[:N_HEATMAP] == 0] = float('nan')  # mask padding
            loss["heatmap/log_total_rates"] = total_rates.detach().cpu()
    
            # Per-token-type rate at each position: the rate of the actual
            # token that appears at position i+1 (the target)
            target_rates = torch.gather(
                rates[:N_HEATMAP], 2,
                targets[:N_HEATMAP].unsqueeze(-1)
            ).squeeze(-1)  # (N, L)
            target_rates[~valid[:N_HEATMAP]] = float('nan')
            loss["heatmap/log_target_rates"] = torch.log(
                target_rates.clamp(min=1e-12)
            ).detach().cpu()
    
            # Inter-event times heatmap: (N_HEATMAP, L)
            dt_heatmap = delta_t[:N_HEATMAP].clone()
            dt_heatmap[~valid[:N_HEATMAP]] = float('nan')
            loss["heatmap/log_inter_event_times"] = torch.log(dt_heatmap.clamp(min=1e-12)).detach().cpu()
            dt_heatmap[~is_syn[:N_HEATMAP]] = float('nan')   
            loss["heatmap/log_inter_event_times_synonly"] = torch.log(dt_heatmap.clamp(min=1e-12)).detach().cpu()
    
            # Synthetic mask overlay: (N_HEATMAP, L)
            syn_heatmap = is_syn[:N_HEATMAP].float()
            syn_heatmap[idx[:N_HEATMAP] == 0] = float('nan')
            loss["heatmap/synthetic_mask"] = syn_heatmap.detach().cpu()

            # Pre-clamp inter-event times heatmap: same shape as heatmap/inter_event_times
            age_pre_clamp = self.raw_model._last_compression_stats.get("age_pre_clamp", None)
            if age_pre_clamp is not None:
                age_pc = age_pre_clamp[:, :-1].to(age.device)   # ← slice off last col to match age
                # targets_age is unchanged; only the input ages differ
                dt_pre_clamp = targets_age - age_pc
                dt_pre_clamp = dt_pre_clamp[:N_HEATMAP].clone()
                dt_pre_clamp[~valid[:N_HEATMAP]] = float('nan')
                # only show synthetic positions, real ones are identical to the existing heatmap
                loss["heatmap/log_inter_event_times_pre_clamp_all"] = torch.log(dt_pre_clamp.clamp(min=1e-12)).detach().cpu()
                dt_pre_clamp[~is_syn[:N_HEATMAP]] = float('nan')   
                loss["heatmap/log_inter_event_times_pre_clamp_synonly"] = torch.log(dt_pre_clamp.clamp(min=1e-12)).detach().cpu()
            
            # ── Compression diagnostics ──
            stats = self.raw_model._last_compression_stats
            total_c = stats["total_clusters"]
            total_t = stats["total_tokens"]
            total_syn = stats["total_synthetic_tokens"]
            
            loss["diagnostics/compressed_clusters_frac"] = torch.tensor(
                stats["compressed_clusters"] / total_c if total_c > 0 else 0.0
            )
            loss["diagnostics/compressed_tokens_frac"] = torch.tensor(
                stats["compressed_tokens"] / total_t if total_t > 0 else 0.0
            )
            loss["diagnostics/compressed_clusters"] = torch.tensor(
                float(stats["compressed_clusters"])
            )
            loss["diagnostics/compressed_tokens"] = torch.tensor(
                float(stats["compressed_tokens"])
            )
            loss["diagnostics/total_clusters"] = torch.tensor(float(total_c))
            loss["diagnostics/total_tokens"] = torch.tensor(float(total_t))
            
            loss["diagnostics/displaced_tokens"] = torch.tensor(
                float(stats["displaced_tokens"])
            )
            loss["diagnostics/displaced_tokens_frac"] = torch.tensor(
                stats["displaced_tokens"] / total_syn if total_syn > 0 else 0.0
            )
            loss["diagnostics/mean_displacement"] = torch.tensor(
                stats["mean_displacement"]
            )
            loss["diagnostics/max_displacement"] = torch.tensor(
                stats["max_displacement"]
            )
            
            loss["diagnostics/mean_cluster_size"] = torch.tensor(
                float(total_t) / float(total_c) if total_c > 0 else 0.0
            )
            loss["diagnostics/max_cluster_size"] = torch.tensor(
                float(stats["max_cluster_size"])
            )
            loss["diagnostics/mean_cluster_R"] = torch.tensor(
                stats["mean_cluster_R"]
            )
            loss["diagnostics/max_cluster_R"] = torch.tensor(
                stats["max_cluster_R"]
            )

    
        else:
            with self.ctx:
                _, loss, _ = self.model(*batch_data)
    
        return loss
    
    @torch.no_grad()
    def estimate_loss(self, *args, **kwargs) -> tuple[dict, dict]:
        self.model.eval()
        eval_loss = {}
        SKIP_KEYS = {"heatmap/", "diagnostics/"}
    
        for split in ["train", "val"]:
            eval_ds = self.train_ds if split == "train" else self.val_ds
            estimate_iter = train_iter(
                seed=self.cfg.seed,
                total_size=len(eval_ds),
                batch_size=self.cfg.batch_size,
                world_size=self.world_size,
                rank=self.rank,
            )
            split_loss = defaultdict(float)
            for _ in range(self.cfg.eval_iters):
                batch_idx = next(estimate_iter)
                batch_data = eval_ds.get_batch(batch_idx)
                loss = self.mini_step(batch_data=batch_data)
                for key in loss.keys():
                    if not any(key.startswith(s) for s in SKIP_KEYS):
                        split_loss[key] += loss[key].item()
            split_loss = dict(split_loss)
            for key in split_loss.keys():
                split_loss[key] /= self.cfg.eval_iters
            eval_loss[split] = split_loss
        self.model.train()
        return eval_loss["train"], eval_loss["val"]

    def train(self):

        if self.cfg.compile:
            print("compiling the model... (takes a ~minute)")
            self.model = torch.compile(self.model)

        while True:

            # evaluate the loss on train/val sets and write checkpoints
            if self.iter_num % self.cfg.eval_interval == 0 and self.iter_num > 0:
                _, val_loss = self.estimate_loss()
                self.logger.eval_step(step=self.iter_num, loss=val_loss)

            self.logger.ckpt_step(step=self.iter_num)

            if self.iter_num == 0 and self.cfg.eval_only:
                break

            # forward backward update, with optional gradient accumulation to simulate larger batch size
            # and using the GradScaler if data type is float16``
            for i in range(self.cfg.gradient_accumulation_steps):
                with self.backend.get_context_for_microstep_forward(
                    model=self.model,
                    microstep_idx=i,
                    gradient_accumulation_steps=self.cfg.gradient_accumulation_steps,
                ):
                    batch_idx = next(self.train_iter)
                    batch_data = self.train_ds.get_batch(batch_idx)
                    loss = self.mini_step(batch_data=batch_data)

                # backward pass, with gradient scaling if training in fp16
                # In the training loop
                SKIP_KEYS = {k for k in loss.keys()
                             if k.startswith("diagnostics/") or k.startswith("heatmap/")}
                loss_agg = sum([loss[key] for key in loss.keys() if key not in SKIP_KEYS])
                self.scaler.scale(loss_agg).backward()

            # clip the gradient
            if self.cfg.optim.grad_clip != 0.0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.optim.grad_clip
                )

            self.logger.train_step(step=self.iter_num, loss=loss)
            # step the optimizer and scaler if training in fp16
            self.scaler.step(self.optimizer)
            self.scaler.update()
            # flush the gradients as soon as we can, no need for this memory anymore
            self.optimizer.zero_grad(set_to_none=True)
            self.scheduler.step()

            self.iter_num += 1
            # termination conditions
            if self.iter_num > self.cfg.optim.max_iters:
                break


@dataclass
class GenerateConfig:
    ckpt: str = "delphi-2m-og/ckpt.pt"
    prompt_age: None | int = None
    prompt_lifestyle: bool = True
    interval: float = 1.0
    batch_size: int = 512
    subsample: None | int = None
    n_repeats: int = 1
    stop_at_block_size: bool = True
    max_new_tokens: int = 128
    prompt_no_event: bool = False

    @classmethod
    def from_cli(cls):
        """Parse from command line arguments"""
        # Create structured config from dataclass defaults
        schema = OmegaConf.structured(cls)
        # Parse CLI args (format: key=value)
        cli = OmegaConf.from_cli()
        # Merge: CLI overrides defaults
        merged = OmegaConf.merge(schema, cli)
        # Convert back to dataclass instance
        return OmegaConf.to_object(merged)

    @classmethod
    def auto(cls, **overrides):
        """
        Automatically choose:
        - Interactive env → use defaults + overrides
        - CLI → parse arguments
        """
        if "ipykernel" in sys.modules or "IPython" in sys.modules:
            print("Running in interactive environment")
            schema = OmegaConf.structured(cls)
            override_conf = OmegaConf.create(overrides)
            merged = OmegaConf.merge(schema, override_conf)
            return OmegaConf.to_object(merged)
        else:
            return cls.from_cli()


def load_ckpt(ckpt_path):

    ckpt_path = Path(ckpt_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dict = torch.load(ckpt_path, map_location=device)
    model_type = ckpt_dict["model_type"]
    if model_type == "delphi-2m":
        model_cfg_cls = Delphi2MConfig
        model_cls = Delphi2M
    elif model_type == "delphi-m4":
        model_cfg_cls = DelphiM4Config
        model_cls = DelphiM4
    else:
        raise ValueError

    pprint.pp(ckpt_dict["model_args"])
    model_cfg = model_cfg_cls(**ckpt_dict["model_args"])
    model = model_cls(model_cfg)  # type: ignore
    model.load_state_dict(ckpt_dict["model"], strict=False)
    missing, unexpected = model.load_state_dict(ckpt_dict["model"], strict=False)
    print("missing:", missing)
    print("unexpected:", unexpected)
    model.to(device)
    model = model.eval()

    return model, ckpt_dict
