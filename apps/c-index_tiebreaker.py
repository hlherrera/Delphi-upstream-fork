# +
import argparse
import json
import math
import os

DELPHI_DATA_DIR = os.environ["DELPHI_DATA_DIR"]
DELPHI_CKPT_DIR = os.environ["DELPHI_CKPT_DIR"]
DELPHI_CKPT_READ = DELPHI_CKPT_DIR
DELPHI_CKPT_WRITE = DELPHI_CKPT_DIR

import pprint
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
import random

from delphi.data.ukb import UKBDataset

from delphi.eval import (
    DiseaseRatesCollator,
    EventTimeCollator,
    SexCollator,
    correct_time_offset,
)
from delphi.experiment import eval_iter, load_ckpt, move_batch_to_device

from delphi.model.tiebreaker import TieBreaker
from delphi.model.tiebreaker import log_at_prev_dx

def untie_idx(age: torch.Tensor, targets_age: torch.Tensor):
    dt = targets_age - age
    is_tie = dt == 0
    is_tie[age == -1e4] = False
    corr_idx = torch.where(is_tie, 0, torch.arange(age.shape[1], device=age.device))
    corr_idx = torch.cummax(corr_idx, dim=1)[0]
    return corr_idx


def dissolve_ties(
    idx: torch.Tensor,          # (B, L) src tokens
    age: torch.Tensor,          # (B, L) src ages
    targets_age: torch.Tensor,  # (B, L) target ages
    outputs: dict[str, torch.Tensor],  # must contain "logits" (B, L, V)
) -> dict[str, torch.Tensor]:
    """
    For tied positions (where targets_age == age, i.e. dt == 0),
    replace the logit at that position with the logit from the last
    preceding non-tied position (the first token before the tie cluster).
    
    This prevents information leakage: tied tokens share a timestamp,
    so the model's logit at position i already attended to other tokens
    in the same cluster. We instead use the logit from just before the
    cluster started — where the model had no knowledge of the cluster contents.
    """
    corr_idx = untie_idx(age, targets_age)  # (B, L)

    out = {}
    batch_size = corr_idx.shape[0]
    for key, tensor in outputs.items():
        if tensor.dim() <= 1 or tensor.shape[0] != batch_size:
            out[key] = tensor
            continue
        indices = corr_idx.unsqueeze(-1).expand_as(tensor) if tensor.dim() > 2 else corr_idx
        out[key] = torch.take_along_dim(tensor, indices, dim=1)
    return out


# +
class ConcordanceCollator:

    def __init__(
        self,
        dis_rates,
        onset_times,
        is_female,
        offset,
        chunk_size=8192,
        max_gap_days=1826.25,
    ):
        # Flatten case events: each non-NaN entry in dis_rates is a case
        case_participants, case_tokens = (~torch.isnan(dis_rates)).nonzero(
            as_tuple=True
        )
        self.case_scores = dis_rates[case_participants, case_tokens].float()
        self.case_times = onset_times[case_participants, case_tokens].float()
        self.case_tokens = case_tokens
        self.case_participants = case_participants
        self.case_sex = is_female[case_participants].cpu().numpy()

        self.query_times = self.case_times - offset
        self.onset_times = onset_times
        self.chunk_size = chunk_size
        self.max_gap_days = max_gap_days

        E = len(case_participants)
        self.concordant_pairs = np.zeros(E, dtype=np.float64)
        self.total_pairs = np.zeros(E, dtype=np.float64)
        self.participant_offset = 0

    def step(self, age, scores):
        B, L, V = scores.shape
        device = scores.device
        E_total = len(self.case_tokens)
        j_globals = torch.arange(B, device=device) + self.participant_offset

        for e_start in range(0, E_total, self.chunk_size):
            e_end = min(e_start + self.chunk_size, E_total)
            E_c = e_end - e_start

            chunk_query_times = self.query_times[e_start:e_end]
            chunk_case_times = self.case_times[e_start:e_end]
            chunk_tokens = self.case_tokens[e_start:e_end]
            chunk_participants = self.case_participants[e_start:e_end]
            chunk_scores = self.case_scores[e_start:e_end]

            # Batched searchsorted: (B, L) sorted × (B, E_c) queries → (B, E_c) indices
            idx_mat = (
                torch.searchsorted(
                    age.contiguous(),
                    chunk_query_times.unsqueeze(0).expand(B, -1).contiguous(),
                    right=True,
                )
                - 1
            )
            idx_c = idx_mat.clamp(0, L - 1)

            # Timestamps and scores at each found position
            t_at = age.gather(1, idx_c)
            flat_b = (
                torch.arange(B, device=device).unsqueeze(1).expand(-1, E_c).reshape(-1)
            )
            ctrl_scores = scores[
                flat_b,
                idx_c.reshape(-1),
                chunk_tokens.unsqueeze(0).expand(B, -1).reshape(-1),
            ].reshape(B, E_c)

            # Validity: within timeline and not padding
            valid = (idx_mat >= 0) & (t_at > 0)
            # Max gap: control score must be within max_gap of query time
            valid &= (chunk_query_times.unsqueeze(0) - t_at) < self.max_gap_days
            # At-risk: control had not yet developed disease at the case's event time
            j_onset = self.onset_times[
                j_globals.unsqueeze(1), chunk_tokens.unsqueeze(0).expand(B, -1)
            ]
            valid &= j_onset.isnan() | (j_onset > chunk_case_times.unsqueeze(0))
            # Do not compare a case to itself
            valid &= j_globals.unsqueeze(1) != chunk_participants.unsqueeze(0)

            self.concordant_pairs[e_start:e_end] += (
                (valid & (ctrl_scores.float() < chunk_scores.unsqueeze(0)))
                .sum(0)
                .cpu()
                .numpy()
            )
            self.total_pairs[e_start:e_end] += valid.sum(0).cpu().numpy()

        self.participant_offset += B

    def finalize(self):
        return (
            self.case_sex,
            self.case_tokens.cpu().numpy(),
            self.total_pairs,
            self.concordant_pairs,
        )


def parse_modalities(modalities):
    if modalities is None:
        return None, None
    if len(modalities) == 1 and modalities[0].endswith(".yaml"):
        path = Path(modalities[0])
        with open(path) as f:
            return yaml.safe_load(f), path.stem
    return modalities, None


# +
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", type=str, default="delphi-m4/delphi-m4/ckpt.pt")
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--min_time_gap", type=float, default=0)
parser.add_argument(
    "--max_gap",
    type=float,
    default=5,
    help="Maximum allowed gap in years between case query time and control score time",
)
parser.add_argument("--fname", type=str)

if "ipykernel" in sys.modules:
    print("Running in Jupyter")
    args = parser.parse_args([])
    args.ckpt = "delphi-2m/baseline/ckpt.pt"
else:
    args = parser.parse_args()

if args.fname is None:
    args.fname = "cindex"


print("args:")
pprint.pp(vars(args))

# +
ckpt = Path(DELPHI_CKPT_DIR) / args.ckpt
model, ckpt_dict = load_ckpt(ckpt)
device = "cuda" if torch.cuda.is_available() else "cpu"

_UKBDATASET_KEYS = {
    "data_dir", "subject_list", "no_event_interval", "no_event_mode",
    "block_size", "perturb", "perturb_list", "exclude", "exclude_list",
    "crop_mode", "break_clusters", "additional_dx_token",
    "seed", "deterministic", "memmap", "time_reassign_mode",
}
data_args = {k: v for k, v in ckpt_dict["data_args"].items() if k in _UKBDATASET_KEYS}
data_args["subject_list"] = "participants/val_fold.bin"
data_args["deterministic"] = True

print("data_args:")
pprint.pp(data_args)

#-
tiebreaker_rng = torch.Generator(device=device)
SEED = 42 #random.randint(0, 2**32 - 1)
tiebreaker_rng.manual_seed(SEED)
time_reassign_mode = ckpt_dict.get("cfg", {}).get("time_reassign_mode", "deterministic")
dx_token = getattr(model.config, "dx_token", None)
whitelist = getattr(model.config, "whitelist", None)
if dx_token is None:
    raise ValueError(
        "dx_token is None"
    )
if time_reassign_mode is None:
    raise ValueError(
        "time_reassignment_mode is None"
    )
tiebreaker = TieBreaker(
    mode=time_reassign_mode,
    model=model,
    dx_token=dx_token,
    diagnostics=False,
    generator=tiebreaker_rng,
)
# -

ds = UKBDataset(**data_args)

# +
offset_days = args.min_time_gap * 365.25
model_targets = model.targets.to(device)
model_targets = model_targets[model_targets != 1]
model_targets = model_targets[model_targets != 0]
model_targets = model_targets[model_targets != 1270]

dis_collator = DiseaseRatesCollator(targets=model_targets)
sex_collator = SexCollator()
onset_collator = EventTimeCollator(vocab_size=int(model_targets.max()) + 3) #+1

it = tqdm(
    eval_iter(total_size=len(ds), batch_size=args.batch_size),
    total=math.ceil(len(ds) / args.batch_size),
    desc="Phase 1",
    leave=False,
)
with torch.no_grad():
    for batch_idx in it:
        batch_data = ds.get_batch(batch_idx)
        batch_data = move_batch_to_device(args=batch_data, device=device)
        idx, age, targets_, targets_age_ = batch_data
        
        full_idx = torch.cat([idx, targets_[:, [-1]]], dim=1)
        full_age = torch.cat([age, targets_age_[:, [-1]]], dim=1)

        tiebreaker_rng.manual_seed(SEED)
        
        full_idx, full_age, out = tiebreaker(full_idx, full_age, whitelist=whitelist)

        idx = full_idx[:, :-1]
        age = full_age[:, :-1]
        targets_ = full_idx[:, 1:]
        targets_age_ = full_age[:, 1:]

        out_dict, _, _ = model(idx, age, targets_, targets_age_)
        # out_dict = dissolve_ties(idx, age, targets_age_, out_dict)
        # logits = out_dict["logits"].half()
        logits = log_at_prev_dx(
            idx=idx,
            logits=out_dict["logits"],  # (B, L, V)
            dx_token=dx_token,
            whitelist=whitelist,
        )
        
        t0 = age          
        t1 = targets_age_  
        x0 = idx
        x1 = targets_
        
        t0_off, logits_off = correct_time_offset(t0, t1, logits, offset=offset_days)
        dis_collator.step(tokens=x1, timesteps=t0_off, logits=logits_off)
        sex_collator.step(tokens=x0)
        onset_collator.step(tokens=x1.cpu(), timestep=t1.cpu())

        

dis_rates, dis_times = dis_collator.finalize()  # (N, V)
is_female = sex_collator.finalize()  # (N,)
onset_times, _ = onset_collator.finalize()
onset_times = torch.from_numpy(onset_times)  # (N, V)

# Move tensors to device for Phase 2
dis_rates = dis_rates.to(device)
onset_times = onset_times.to(device)
is_female = is_female.to(device)

# +
concordance_collator = ConcordanceCollator(
    dis_rates=dis_rates,
    onset_times=onset_times,
    is_female=is_female,
    offset=offset_days,
    max_gap_days=args.max_gap * 365.25,
)

it2 = tqdm(
    eval_iter(total_size=len(ds), batch_size=args.batch_size),
    total=math.ceil(len(ds) / args.batch_size),
    desc="Phase 2",
    leave=False,
)
with torch.no_grad():
    for batch_idx in it2:
        batch_data = ds.get_batch(batch_idx)
        batch_data = move_batch_to_device(args=batch_data, device=device)
        idx, age, targets, targets_age = batch_data

        full_idx = torch.cat([idx, targets[:, [-1]]], dim=1)
        full_age = torch.cat([age, targets_age[:, [-1]]], dim=1)

        tiebreaker_rng.manual_seed(SEED)
        
        full_idx, full_age, out = tiebreaker(full_idx, full_age, whitelist=whitelist)

        idx = full_idx[:, :-1]
        age = full_age[:, :-1]
        targets = full_idx[:, 1:]
        targets_age = full_age[:, 1:]

        out_dict, _, _ = model(idx, age, targets, targets_age)
        # out_dict = dissolve_ties(idx, age, targets_age, out_dict)
        # scores = out_dict["logits"].half()
        scores = log_at_prev_dx(
            idx=idx,
            logits=out_dict["logits"],  # (B, L, V)
            dx_token=dx_token,
            whitelist=whitelist,
        )

        concordance_collator.step(age=age, scores=scores)

case_sex, case_tokens, total_pairs, concordant = concordance_collator.finalize()
# -

# Aggregate C-index per disease per sex
result = {}
for d_int in np.unique(case_tokens):
    d_mask = case_tokens == d_int
    icd = ds.detokenizer.get(int(d_int), str(d_int))
    result[icd] = {}
    for sex_label, sex_mask in [
        ("female", case_sex),
        ("male", ~case_sex),
    ]:
        mask = d_mask & sex_mask
        n_events = int(mask.sum())
        n_pairs = int(total_pairs[mask].sum())
        conc = concordant[mask].sum()
        c_index = round(float(conc / n_pairs), 4) if n_pairs > 0 else None
        result[icd][sex_label] = {
            "c_index": c_index,
            "n_events": n_events,
            "n_pairs": n_pairs,
        }


pprint.pp(result.get("death", result.get(next(iter(result)), {})))


ckpt_path = Path(args.ckpt)
ckpt_dir_name = "_".join(ckpt_path.parts[:-1])  # e.g. "delphi-2m_baseline"

out_dir = Path("delphi_ckpts/c-index") / Path(*ckpt_path.parts[:-1])
os.makedirs(out_dir, exist_ok=True)
out_path = out_dir / f"{args.fname}.json"
with open(out_path, "w") as f:
    json.dump(result, f, indent=4)
print(f"Saved to {out_path}")