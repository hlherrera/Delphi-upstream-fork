import itertools
from typing import Literal

import numpy as np


def collate_batch(
    batch_data: list[np.ndarray], fill_value: int | float = 0, pad_left: bool = True
) -> np.ndarray:

    max_len = max([bd.size for bd in batch_data])
    collated_batch = np.full(
        shape=(len(batch_data), max_len),
        fill_value=fill_value,
        dtype=batch_data[0].dtype,
    )
    for i, bd in enumerate(batch_data):
        if bd.size > 0:
            if pad_left:
                collated_batch[i, -bd.size :] = bd
            else:
                collated_batch[i, : bd.size] = bd

    return collated_batch


def collate_batches(
    batch_data: list[np.ndarray], fill_value: int | float = 0, pad_left: bool = True
) -> np.ndarray:

    max_len = max([bd.shape[1] for bd in batch_data])
    n_lst = np.array([bd.shape[0] for bd in batch_data])
    collated_batch = np.full(
        shape=(n_lst.sum(), max_len),
        fill_value=fill_value,
        dtype=batch_data[0].dtype,
    )

    s = 0
    for i, bd in enumerate(batch_data):
        l = bd.shape[0]
        if pad_left:
            collated_batch[s : s + l, -bd.shape[1] :] = bd
        else:
            collated_batch[s : s + l, : bd.shape[1]] = bd
        s += l

    return collated_batch


def identity_transform(*args, **kwargs):
    return args


def forward_fill(dt, mask):
    idx = np.arange(len(dt))
    val_idx = np.where(~mask, idx, 0)
    ffill_idx = np.maximum.accumulate(val_idx)
    return dt[ffill_idx]

def dissolve_clusters(
    x: np.ndarray,
    t: np.ndarray,
    rng: np.random.Generator,
    whitelist: np.ndarray,
    dx_token: int,
    min_delta: float = 0.01,
):
    t = t.copy()
    x = x.copy()

    # ── Save original times before any perturbation ──
    t_original = t.copy()

    is_dis = ~np.isin(x, whitelist)
    uniq_t = np.unique(t[is_dis])
    diag_t = uniq_t
    diag_x = np.full_like(diag_t, fill_value=dx_token)
    dt = np.diff(t)
    dt = np.insert(dt, 0, t[0])
    dt = forward_fill(dt, dt == 0)
    assert dt.min() >= 0
    perturb_t = rng.uniform(size=len(dt))
    perturb_t *= dt
    t[is_dis] = t[is_dis] - perturb_t[is_dis]

    # ── Enforce minimum delta to BOTH left boundary and dx_token ──
    dis_indices = np.where(is_dis)[0]
    fixed_times_all = np.concatenate((t[~is_dis], diag_t))
    for orig_time in uniq_t:
        orig_mask = t_original[dis_indices] == orig_time
        group_idx = dis_indices[orig_mask]
        if len(group_idx) == 0:
            continue
        prev_fixed = fixed_times_all[fixed_times_all < orig_time]
        lower_bound = prev_fixed[-1] if len(prev_fixed) > 0 else -np.inf
        available = orig_time - lower_bound
        n = len(group_idx)
        if available >= 2 * min_delta:
            left_min = lower_bound + min_delta
            right_max = orig_time - min_delta
        else:
            margin = available / (n + 1)
            left_min = lower_bound + margin
            right_max = orig_time - margin
        for idx in group_idx:
            t[idx] = np.clip(t[idx], left_min, right_max)

    # ── Concatenate dx tokens ──
    t_final = np.concatenate((t, diag_t))
    x_final = np.concatenate((x, diag_x))

    # ── Assign each token its origin dx timestamp for sort priority ──
    n_orig = len(t)
    origin_dx = np.empty(len(t_final), dtype=np.float64)

    # whitelist tokens — origin is their own time
    origin_dx[:n_orig] = t_final[:n_orig]

    # dissolved tokens — origin is their exact pre-perturbation time
    dis_mask_full = np.zeros(len(t_final), dtype=bool)
    dis_mask_full[:n_orig] = is_dis
    origin_dx[dis_mask_full] = t_original[is_dis]

    # dx tokens appended at end — origin is themselves
    origin_dx[n_orig:] = diag_t

    # ── Priority within same (t_final, origin_dx) group ──
    # 0 = dissolved of this dx (before dx)
    # 1 = dx token itself
    # 2 = whitelist tokens (after dx, anchor for next cluster)
    DEATH_TOKEN = 1269
    is_dx_final = x_final == dx_token
    is_wl_final = np.isin(x_final, whitelist)
    is_dis_final = dis_mask_full
    is_death_final = x_final == DEATH_TOKEN
    
    priority = np.where(
        is_dis_final, 0,          # dissolved before their dx
        np.where(
            is_dx_final, 1,        # dx after its dissolved
            np.where(
                is_death_final, 3, # death token last of all whitelist
                np.where(
                    is_wl_final, 2,  # whitelist after dx, before death
                    4                # should not exist
                )
            )
        )
    )
    #Note that is_death_final must be checked before is_wl_final in the nested np.where — otherwise the death token would match is_wl_final first and get priority=2 like other whitelist tokens, since it's also in the whitelist.

    # ── Shift death token if it ties with any other non-padding token ──
    death_mask = x_final == DEATH_TOKEN
    if death_mask.any():
        death_idx = np.where(death_mask)[0][0]
        death_time = t_final[death_idx]
        others_at_same_time = (t_final == death_time) & ~death_mask
        if others_at_same_time.any():
            t_final[death_idx] = death_time + 1.0

    # ── Sort: primary=t_final, secondary=origin_dx, tertiary=priority ──
    sort_idx = np.lexsort((priority, origin_dx, t_final))
    t_final = t_final[sort_idx]
    x_final = x_final[sort_idx]

    return x_final.astype(np.uint32), t_final.astype(np.float32)

def pack_clusters(tokens, timesteps, whitelist, dx_token=1):
    batch_size = tokens.shape[0]
    is_dx_token = tokens == dx_token
    if dx_token == 1:
        prev_token = np.concatenate(
            (np.full((batch_size, 1), fill_value=0), tokens[:, :-1]), axis=1
        )
        is_dx_token = np.logical_and(is_dx_token, ~np.isin(prev_token, whitelist))
    to_pack = ~np.isin(tokens, whitelist)
    timesteps = backward_fill(timesteps, to_pack, axis=1)

    tokens[is_dx_token] = 0
    timesteps[is_dx_token] = -1e4

    sort_by_age = np.argsort(timesteps, axis=1)
    timesteps = np.take_along_axis(timesteps, sort_by_age, axis=1)
    tokens = np.take_along_axis(tokens, sort_by_age, axis=1)

    return tokens, timesteps

# def pack_clusters(tokens, timesteps, whitelist, dx_token=1):
#     batch_size = tokens.shape[0]

#     is_whitelist = np.isin(tokens, whitelist)
#     is_dx_token = tokens == dx_token

#     # A dx_token inserted by dissolve_clusters is one that is NOT preceded by
#     # a whitelist token (since dissolve inserts dx tokens at diagnosis times,
#     # and real dx_token==1 that act as BOS are preceded by nothing / whitelist).
#     # When dx_token==1, we distinguish inserted dx tokens from BOS-like ones:
#     # an inserted dx token is not immediately after a whitelist token.
#     if dx_token == 1:
#         prev_token = np.concatenate(
#             (np.full((batch_size, 1), fill_value=0), tokens[:, :-1]), axis=1
#         )
#         # Inserted dx tokens: dx_token not preceded by a whitelist token
#         is_inserted_dx = np.logical_and(is_dx_token, ~np.isin(prev_token, whitelist))
#     else:
#         is_inserted_dx = is_dx_token

#     # Tokens to pack back into clusters: non-whitelist, non-dx tokens
#     to_pack = ~is_whitelist & ~is_inserted_dx

#     # ── Restore timestamps: assign each dissolved token the timestamp of its
#     #    following dx token (the cluster's original time). This is the inverse
#     #    of the perturbation in dissolve_clusters. ──
#     # backward_fill replaces to_pack positions with the next non-to_pack value,
#     # which will be the dx token's timestamp (since dissolved tokens were sorted
#     # just before their dx token).
#     timesteps = backward_fill(timesteps, to_pack, axis=1)

#     # ── Remove inserted dx tokens by zeroing them out and sorting to front ──
#     tokens[is_inserted_dx] = 0
#     timesteps[is_inserted_dx] = -1e4

#     # ── Sort by timestamp to restore original order ──
#     # Within the same timestamp, we want whitelist tokens to come after
#     # non-whitelist (diagnosis) tokens, matching the original cluster layout.
#     # Use a secondary key: whitelist tokens get priority 1, others get 0.
#     DEATH_TOKEN = 1269
#     is_death = tokens == DEATH_TOKEN

#     # priority: 0 = non-whitelist (dx codes), 1 = whitelist, 2 = death token
#     priority = np.where(
#         is_death, 2,
#         np.where(is_whitelist & ~is_inserted_dx, 1, 0)
#     )

#     # Lexsort each row: primary = timestep, secondary = priority
#     for i in range(batch_size):
#         sort_idx = np.lexsort((priority[i], timesteps[i]))
#         timesteps[i] = timesteps[i][sort_idx]
#         tokens[i] = tokens[i][sort_idx]

#     return tokens, timesteps


def backward_fill(t, mask, axis=-1):
    """
    Args:
        t: Data array (e.g. shape [Batch, Time])
        mask: Boolean mask, True indicates missing value
        axis: The axis to fill along (default -1)
    """
    idx_len = t.shape[axis]

    # 1. Create indices [0, 1, ... L-1]
    # We reshape it so it broadcasts against t (e.g. shape [1, L] for 2D)
    idx = np.arange(idx_len)
    shape_view = [1] * t.ndim
    shape_view[axis] = idx_len
    idx = idx.reshape(shape_view)

    # 2. Fill masked areas with the LAST index (L-1)
    # This prepares the array for minimum accumulation from right-to-left
    val_idx = np.where(~mask, idx, idx_len - 1)

    # 3. Propagate indices backwards
    # NumPy accumulate works left-to-right, so we:
    # Flip -> Accumulate Minimum -> Flip Back
    val_idx_flipped = np.flip(val_idx, axis=axis)
    bfill_idx_flipped = np.minimum.accumulate(val_idx_flipped, axis=axis)
    bfill_idx = np.flip(bfill_idx_flipped, axis=axis)

    # 4. Use take_along_axis to fetch values
    # t[bfill_idx] would not work correctly in 2D+
    return np.take_along_axis(t, bfill_idx, axis=axis)


def append_no_event(
    x: np.ndarray,
    t: np.ndarray,
    rng: np.random.Generator,
    interval: float,
    mode: str = "random",
    token: int = 1,
) -> tuple[np.ndarray, np.ndarray]:

    if mode == "random":
        max_age = np.max(t)
        # add 1e-6 to ensure no_event does not co-occur with first token
        min_age = max(np.min(t[t >= 0]), 0) + 1e-6
        age_range = max_age - min_age
        n = int(age_range // interval) - 1
        if n <= 0:
            no_event_t = np.array([])
        else:
            no_event_t = rng.uniform(min_age, max_age, size=(n,))
    elif mode == "regular":
        max_age = np.max(t)
        min_age = max(np.min(t[t >= 0]), 0) + 1e-6
        age_range = max_age - min_age
        n = int(age_range // interval) - 1
        if n <= 0:
            no_event_t = np.array([])
        else:
            no_event_t = np.linspace(min_age, max_age, num=n)
    elif mode == "legacy-random":
        min_age = np.min(t[t >= 0])
        max_age = np.max(t)
        no_event_t = rng.uniform(1, 36525, size=(int(36525 / interval),))
        no_event_t = no_event_t[
            np.logical_and(no_event_t >= min_age, no_event_t < max_age)
        ]
    elif mode == "exponential":
        rate = 1 / interval
        dt = np.diff(t)
        n_gaps = len(dt)
        max_per_gap = int(rate * dt.max() * 4)
        exp_samples = rng.exponential(1 / rate, size=(n_gaps, max_per_gap))
        cumsum = np.cumsum(exp_samples, axis=1)
        valid_mask = cumsum < dt[:, None]
        absolute_times = t[:-1, None] + cumsum
        no_event_t = absolute_times[valid_mask]
    else:
        raise ValueError

    no_event_t = no_event_t.astype(np.float32)
    no_event_x = np.full(no_event_t.shape, token)

    x = np.concatenate((x, no_event_x))
    t = np.concatenate((t, no_event_t))

    return x, t


def move_to_last(x: np.ndarray, t: np.ndarray, token: int):

    n = (x == token).sum()
    assert n < 2
    if n > 0:
        idx = np.zeros_like(x)
        idx[x == token] = 1
        move_last = np.argsort(x, stable=True)
        x = x[move_last]
        t = t[move_last]

    return x, t


def _crop_slice(mode, max_len, block_size, rng):
    if mode == "left":
        start = 0
    elif mode == "right":
        start = max_len - block_size
    elif mode == "random":
        start = rng.integers(0, max_len - block_size + 1)
    else:
        raise ValueError
    return slice(start, start + block_size)


def crop_contiguous(
    x: np.ndarray,
    *args: np.ndarray,
    block_size: int,
    rng: np.random.Generator,
    mode: Literal["left", "right", "random"] = "left",
):
    """
    input sequences should be sorted according to time
    """

    L = x.shape[0]
    if L <= block_size:
        return (x, *args) if args else x
    else:
        cut = _crop_slice(mode, L, block_size, rng)
        if args:
            return x[cut], *[arr[cut] for arr in args]
        else:
            return x[cut]


def crop_contiguous_multimodal(
    x: np.ndarray,
    biomarker: dict,
    t: np.ndarray,
    m: np.ndarray,
    block_size: int,
    rng: np.random.Generator,
    mode: Literal["left", "right", "random"] = "left",
):
    """
    input sequences should be sorted according to time
    """

    L = x.shape[0]
    if L <= block_size:
        return x, biomarker, t, m
    else:
        keep = _crop_slice(mode, L, block_size, rng)
        mask = np.zeros_like(m).astype(bool)
        mask[keep] = True
        biomarker_keep = dict()
        for modality in biomarker.keys():
            modality_mask = mask[m == modality.value]
            if modality_mask.sum() == 0:
                continue
            else:
                biomarker_keep[modality] = list(
                    itertools.compress(biomarker[modality], modality_mask)
                )

        return x[keep], biomarker_keep, t[keep], m[keep]


def dropout_biomarkers(
    bio_x_dict: dict,
    bio_t: np.ndarray,
    bio_m: np.ndarray,
    rng: np.random.Generator,
    p: float,
) -> tuple[dict, np.ndarray, np.ndarray]:
    if len(bio_t) == 0:
        return bio_x_dict, bio_t, bio_m

    keep = rng.random(size=len(bio_t)) >= p

    new_bio_x_dict = {}
    for modality, bio_x in bio_x_dict.items():
        mod_keep = keep[bio_m == modality.value]
        filtered = [x for x, k in zip(bio_x, mod_keep) if k]
        if len(filtered) > 0:
            new_bio_x_dict[modality] = filtered

    return new_bio_x_dict, bio_t[keep], bio_m[keep]


def sort_by_time(t: np.ndarray, *args: np.ndarray, stable: bool = False):
    s = np.argsort(t, stable=stable)
    t = t[s]
    return t, *[arg[s] for arg in args]


def perturb_time(
    x: np.ndarray,
    t: np.ndarray,
    tokens: np.ndarray,
    rng: np.random.Generator,
    low: float = -20 * 365.25,
    high: float = 40 * 365.25,
):
    to_perturb = np.isin(x, tokens)
    t[to_perturb] += rng.uniform(low=low, high=high, size=(to_perturb.sum(),))
    return x, t


def exclude_tokens(x: np.ndarray, t: np.ndarray, blacklist: np.ndarray):
    to_exclude = np.isin(x, blacklist)
    x = x[~to_exclude]
    t = t[~to_exclude]
    return x, t


def update_tokenizer(base_tokenizer: dict, add_tokenizer: dict) -> tuple[dict, int]:

    assert min(base_tokenizer.values()) == 0, "base tokenizer must start with 0"
    assert min(add_tokenizer.values()) == 1, "additional tokenizer must start with 1"
    offset = len(base_tokenizer) - 1
    for key, value in add_tokenizer.items():
        if key not in base_tokenizer:
            base_tokenizer[key] = value + offset
        else:
            raise ValueError(f"{key} already exists in base tokenizer")
    return base_tokenizer, offset