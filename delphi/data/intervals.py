"""
Interval-aware time reassignment for dissolved clusters.
"""
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
@dataclass
class IntervalInfo:
    """Result of identify_intervals: everything needed for time reassignment."""
    is_synthetic: torch.Tensor   # (B, L) bool
    t_left: torch.Tensor         # (B, L) float — left boundary age
    t_right: torch.Tensor        # (B, L) float — right boundary age
    rate_src: torch.Tensor       # (B, L) long  — position index of left boundary
    interval_id: torch.Tensor    # (B, L) long  — cluster label (-1 for non-synthetic)
@dataclass
class CompressionStats:
    """Diagnostics from reassign_synthetic_times."""
    compressed_clusters: int = 0
    total_clusters: int = 0
    compressed_tokens: int = 0
    total_tokens: int = 0
    displaced_tokens: int = 0
    total_synthetic_tokens: int = 0
    mean_displacement: float = 0.0
    max_displacement: float = 0.0
    mean_cluster_size: float = 0.0
    mean_cluster_R: float = 0.0
    max_cluster_size: int = 0
    max_cluster_R: float = 0.0
    age_pre_clamp: Optional[torch.Tensor] = None


@staticmethod
@torch.no_grad()
def identify_intervals(
    idx: torch.Tensor,
    age: torch.Tensor,
    dx_token: int,
    whitelist: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """
    Vectorized identification of dissolved tokens and their interval
    boundaries.  Called once per batch before time reassignment.
    A dissolved (synthetic) token is any token that:
    - is not padding (0)
    - is not the dx_token itself
    - is not in whitelist (sex, lifestyle, no_event, etc.)
    Its interval is bounded by:
    - LEFT:  the most recent non-synthetic token to its left
                (could be dx_token, no_event, sex, lifestyle, etc.)
    - RIGHT: the next dx_token to its right
    Args:
        idx:           (B, L) token indices
        age:           (B, L) token ages in days
        dx_token:      integer id of the dx_token
        whitelist: list of token ids to exclude from synthetic set
                    (these are the whitelist: no_event, sex, lifestyle)
    Returns:
        dict with keys:
            is_synthetic: (B, L) bool
            t_left:       (B, L) float — left boundary age
            t_right:      (B, L) float — right boundary age (dx_token age)
            rate_src:     (B, L) long  — position index of left boundary
                        (whose rate parameterises the truncated exponential)
            interval_id:  (B, L) long  — unique interval label per cluster
                        (tokens with same interval_id belong to same cluster;
                        -1 for non-synthetic positions)
    """
    B, L = idx.shape
    device = idx.device
    # ── Build the synthetic mask ──
    is_pad = idx == 0
    is_dx = idx == dx_token
    is_whitelisted = torch.zeros_like(idx, dtype=torch.bool)
    if whitelist is not None:
        whitelist_t = torch.tensor(whitelist, device=device, dtype=idx.dtype)
        is_whitelisted = torch.isin(idx, whitelist_t)
    # Non-synthetic = padding OR dx_token OR ignored (whitelist)
    is_non_synthetic = is_pad | is_dx | is_whitelisted
    is_synthetic = ~is_non_synthetic
    # ── Right boundary: next dx_token to the right ──
    # Scan right-to-left using cummin on positions where is_dx is True.
    # For each position, we want the smallest dx position >= current pos.
    INF_POS = L  # sentinel for "no dx_token to the right"
    positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
    # Where is_dx, the right boundary position is the position itself;
    # elsewhere, set to INF_POS so cummin from the right picks up the
    # nearest dx_token.
    right_dx_pos = torch.where(is_dx, positions, INF_POS)
    # Flip, cummin, flip back → propagates nearest dx pos rightward
    right_dx_pos = torch.cummin(right_dx_pos.flip(1), dim=1)[0].flip(1)  # (B, L)
    # Gather the age at the right dx_token position (clamp for safety)
    right_dx_pos_clamped = torch.clamp(right_dx_pos, max=L - 1)
    t_right = torch.gather(age, 1, right_dx_pos_clamped)
    # Invalidate positions with no dx_token to the right
    no_right_dx = right_dx_pos >= L
    t_right[no_right_dx] = -1e4
    # ── Left boundary: most recent non-synthetic token to the left ──
    # Where is_non_synthetic AND not padding, the left boundary is that
    # position; elsewhere -1 so cummax picks up the latest.
    MINUS_ONE = -1
    left_src_pos = torch.where(
        is_non_synthetic & ~is_pad, positions, MINUS_ONE
    )
    left_src_pos = torch.cummax(left_src_pos, dim=1)[0]  # (B, L)
    # Gather the age at the left boundary (clamp for safety)
    left_src_pos_clamped = torch.clamp(left_src_pos, min=0)
    t_left = torch.gather(age, 1, left_src_pos_clamped)
    # Invalidate if no valid left boundary found
    no_left = left_src_pos < 0
    t_left[no_left] = -1e4
    # ── Mark synthetic tokens without valid boundaries as non-synthetic ──
    is_synthetic = is_synthetic & ~no_right_dx & ~no_left & (t_right > t_left)
    # ── Interval ID: group synthetic tokens by their right dx position ──
    # Tokens with the same right_dx_pos belong to the same dissolved cluster.
    interval_id = torch.where(
        is_synthetic, right_dx_pos_clamped, torch.full_like(right_dx_pos, -1)
    )
    # ── Rate source: the left boundary position ──
    rate_src = left_src_pos_clamped
    # ── Detect non-synthetic tokens splitting a cluster ──
    # A "split" occurs when a non-synthetic, non-padding, non-dx token
    # sits between synthetic tokens that share the same right dx_token.
    # Equivalently: a synthetic token's left boundary is AFTER another
    # synthetic token in the same right-dx group.
    warn_split_clusters: bool = False #True for debugging the sequences
    if warn_split_clusters:
        # For each synthetic token, check if there's a non-synthetic
        # (ignored) token between it and the previous synthetic token
        # that shares the same right_dx_pos.
        syn_right = right_dx_pos_clamped.clone()
        syn_right[~is_synthetic] = -1  # mask out non-synthetic
    
        for b in range(B):
            syn_mask_b = is_synthetic[b]
            if not syn_mask_b.any():
                continue
            syn_positions = torch.where(syn_mask_b)[0]
            right_groups = right_dx_pos_clamped[b, syn_positions]
            left_sources = left_src_pos_clamped[b, syn_positions]
    
            # Within each right-dx group, if left_src_pos changes,
            # a non-synthetic token is sitting between cluster members
            prev_right = right_groups[:-1]
            next_right = right_groups[1:]
            prev_left = left_sources[:-1]
            next_left = left_sources[1:]
    
            same_right_group = prev_right == next_right
            different_left = prev_left != next_left
    
            splits = same_right_group & different_left
            if splits.any():
                split_indices = torch.where(splits)[0]
                for si in split_indices:
                    pos_before = syn_positions[si].item()
                    pos_after = syn_positions[si + 1].item()
                    left_before = left_sources[si].item()
                    left_after = left_sources[si + 1].item()
                    
                    cluster_tokens = idx[b, pos_before:pos_after+1].tolist()
                    cluster_ages = age[b, pos_before:pos_after+1].tolist()
                    n_cluster_tokens = pos_after - pos_before + 1
                    
                    print(
                        f"Batch {b}: non-synthetic token splits cluster! "
                        f"Synthetic at pos {pos_before} (left_src={left_before}) "
                        f"and pos {pos_after} (left_src={left_after}) share "
                        f"right_dx_pos={right_groups[si].item()} but have "
                        f"different left boundaries. "
                        f"Tokens in between ids: {idx[b, pos_before+1:pos_after].tolist()} "
                        f"left token id: {idx[b, pos_before].item()} "
                        f"right token id: {idx[b, pos_after].item()} "
                        f"dx token id: {idx[b, right_groups[si]].item()} "
                        f"\nCluster size: {n_cluster_tokens} tokens"
                        f"\nFull cluster token ids:  {cluster_tokens}"
                        f"\nFull cluster token ages: {cluster_ages}"
                    )
                    
                    # context window around cluster
                    context_start = max(0, pos_before - 3)
                    context_end = min(idx.shape[1], pos_after + 4)
                    print(
                        f"Sequence context (pos {context_start} to {context_end-1}): "
                        f"{idx[b, context_start:context_end].tolist()}"
                        f"\nAges at context: "
                        f"{age[b, context_start:context_end].tolist()}"
                    )
                    
    # ── Detect death token occurrence ──
    checK_if_last_token_death: bool = False #True for debugging the DEATH TOKEN
    if checK_if_last_token_death:
        DEATH_TOKEN = 1269
        is_death = idx == DEATH_TOKEN  # (B, L)
        for b in range(B):
            death_positions = torch.where(is_death[b])[0]
            if len(death_positions) == 0:
                continue
            for death_pos in death_positions:
                death_pos = death_pos.item()
                death_age = age[b, death_pos].item()

                # ── Tokens after death ──
                after_positions = torch.where(idx[b, death_pos+1:] != 0)[0]  # exclude padding
                n_after = len(after_positions)
                after_tokens = idx[b, death_pos+1:death_pos+1+n_after].tolist()
                after_ages = age[b, death_pos+1:death_pos+1+n_after].tolist()

                # ── Three tokens before death ──
                context_start = max(0, death_pos - 3)
                before_tokens = idx[b, context_start:death_pos].tolist()
                before_ages = age[b, context_start:death_pos].tolist()

                print(
                    f"\n[DEATH TOKEN] Batch {b}: death token (1269) at pos {death_pos} "
                    f"age={death_age:.2f}"
                    f"\n  Tokens before death (up to 3): {before_tokens}"
                    f"\n  Ages before death:              {before_ages}"
                    f"\n  Tokens after death ({n_after} total): {after_tokens}"
                    f"\n  Ages after death:               {after_ages}"
                )
    
    return {
        "is_synthetic": is_synthetic,
        "t_left": t_left,
        "t_right": t_right,
        "rate_src": rate_src,
        "interval_id": interval_id,
    }

@torch.no_grad()
def compute_interval_rates(model: nn.Module, idx: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
    """
    Lightweight no-gradient forward pass to obtain the model's
    per-event-type intensities at every sequence position.
    Args:
        idx: (B, L) token indices
        age: (B, L) token ages in days
    Returns:
        log_rates: (B, L, V) log-intensities (logits) at each position
    """
    from delphi.model.utils import causal_attention_mask
    was_training = model.training
    model.eval()
    try:
        tok_emb = model.transformer.wte(idx)
        age_emb = model.transformer.wae(age.unsqueeze(-1))
        x = tok_emb + age_emb
        x = model.transformer.drop(x)
        pad = idx > 0
        if model.config.mask_no_event_attention:
            pad = idx > 1
        if model.config.attn_mask == "triangular":
            attn_mask = causal_attention_mask(pad=pad)
        else:
            attn_mask = causal_attention_mask(pad=pad, timestep=age)
        for block in model.transformer.h:
            x, _, _ = block(x, attn_mask)
        x = model.transformer.ln_f(x)
        if not hasattr(model, "lm_head"):
            raise NotImplementedError(
                "compute_interval_rates requires lm_head (loss in "
                "{'default', 'homo_poisson', 'homo_cluster_poisson'})"
            )
        logits = model.lm_head(x)  # (B, L, V)
        return logits
    finally:
        if was_training:
            model.train()

@torch.no_grad()
def reassign_synthetic_times(
    model: nn.Module,
    idx: torch.Tensor,
    age: torch.Tensor,
    dx_token: int,
    whitelist: list[int] | None = None,
    mode: str | None = None,
    generator: torch.Generator | None = None,
    t_min_inter: float = 0.01,
) -> torch.Tensor:
    if mode is None:
        mode = "deterministic"
    
    if dx_token is None:
        raise RuntimeError(
            "reassign_synthetic_times called but dx_token is None."
        )
    info = identify_intervals(
        idx, age, dx_token, whitelist = whitelist
    )
    is_syn = info["is_synthetic"]
    
    if not is_syn.any():
        return age, CompressionStats()

    logits = compute_interval_rates(model, idx, age)
    t_left = info["t_left"]
    t_right = info["t_right"]
    rate_src = info["rate_src"]
    interval_id = info["interval_id"]

    V = logits.shape[-1]
    rate_src_expanded = rate_src.unsqueeze(-1).expand(-1, -1, V)
    src_logits = torch.gather(logits, 1, rate_src_expanded)
    token_ids_expanded = idx.unsqueeze(-1)
    per_token_logits = torch.gather(
        src_logits, 2, token_ids_expanded
    ).squeeze(-1)

    B, L = idx.shape
    age_new = age.clone()
    age_pre_clamp = age.clone()
    # Accumulate stats across batch
    total_compressed_clusters = 0
    total_clusters = 0
    total_compressed_tokens = 0
    total_syn_tokens = 0
    total_displaced_tokens = 0
    all_displacements = []
    all_cluster_sizes = []
    all_cluster_Rs = []
    
    for b in range(B):
        is_syn_b = is_syn[b]  # (L,)
        if not is_syn_b.any():
            continue
        lam_syn = torch.exp(per_token_logits[b, is_syn_b])
        R_syn = (t_right[b] - t_left[b])[is_syn_b]
        tl_syn = t_left[b, is_syn_b]
        interval_id_syn = interval_id[b, is_syn_b]
        
        EPS = 0
        lam_safe = lam_syn.clamp(min=1e-12)
        a = EPS
        b_bound = (R_syn - EPS).clamp(min=2 * EPS)

        
        # ── Compute raw delta ──
        if mode == "sampling":
            F_a = -torch.expm1(-lam_safe * a)
            F_b = -torch.expm1(-lam_safe * b_bound)
            u = torch.rand(
                lam_syn.shape,
                dtype=lam_syn.dtype,
                device=lam_syn.device,
                generator=generator,
            )
            inner = torch.clamp(1.0 - (F_a + u * (F_b - F_a)), min=1e-12)
            delta = -(1.0 / lam_safe) * torch.log(inner)
    
        else:
            exp_a = torch.exp(-lam_safe * a)
            exp_b = torch.exp(-lam_safe * b_bound)
            denom = (exp_a - exp_b).clamp(min=1e-12)
            delta = (a * exp_a - b_bound * exp_b) / denom + 1.0 / lam_safe
            small = (lam_safe * (b_bound - a)) < 1e-4
            delta = torch.where(small, (a + b_bound) * 0.5, delta)
        
        a_t = torch.tensor(EPS, device=delta.device, dtype=delta.dtype)
        delta_pre_clamp = delta.clone() #for logging pre clamp delta
        delta = delta.clamp(min=a_t, max=b_bound)
        """
        This is the conditional mean of the truncated exponential. Mathematically it's always in `[a, b]` — but:
        
        - `denom` is clamped to `1e-12` to avoid division by zero, which can produce arbitrarily large values when `exp_a ≈ exp_b`
        - the `small` fallback to midpoint handles the near-uniform case, but the threshold `1e-4` means there's a boundary region where neither formula is perfectly accurate
        
        So again, the clamp is a safety net for numerical edge cases.
        """
        
        # ── Sort within each cluster ──
        delta_order = delta.argsort(stable=True)
        delta_presorted = delta[delta_order]
        interval_presorted = interval_id_syn[delta_order]
        final_order = interval_presorted.argsort(stable=True)
        order = delta_order[final_order]
        delta_sorted = delta[order]
        interval_id_sorted = interval_id_syn[order]
        R_sorted = R_syn[order]
        unique_intervals, counts = interval_id_sorted.unique_consecutive(
            return_counts=True
        )
        
        # ── Build per-token cluster metadata ──
        cluster_size = torch.empty_like(delta_sorted)
        cluster_R = torch.empty_like(delta_sorted)
        offset = 0
        for c in counts:
            sl = slice(offset, offset + c.item())
            cluster_size[sl] = c.float()
            cluster_R[sl] = R_sorted[offset]
            offset += c.item()
            
        n_gaps = cluster_size + 1
        
        # Sanity check
        offset = 0
        for c in counts:
            sl = slice(offset, offset + c.item())
            R_vals = R_sorted[sl]
            assert torch.allclose(R_vals, R_vals[0:1]), \
                f"R varies within cluster: {R_vals}"
            offset += c.item()
        
        # ── Compute threshold ──
        fits = (t_min_inter * n_gaps) <= cluster_R
        thresh = torch.where(
            fits,
            torch.full_like(cluster_R, t_min_inter),
            cluster_R / n_gaps,
        )

        
        cluster_starts = torch.zeros(len(counts), dtype=torch.long, device=delta.device)
        cluster_starts[1:] = torch.cumsum(counts[:-1], dim=0)
        fits_per_cluster = fits[cluster_starts]
        total_compressed_clusters += int((~fits_per_cluster).sum().item())
        total_clusters += int(counts.shape[0])
        total_compressed_tokens += int((~fits).sum().item())
        total_syn_tokens += int(is_syn_b.sum().item())
        all_cluster_sizes.append(counts)
        all_cluster_Rs.append(cluster_R[cluster_starts])

        
        # ── Forward-backward placement ──
        new_delta_sorted = delta_sorted.clone()
        offset = 0
        for c in counts:
            n = c.item()
            sl = slice(offset, offset + n)
            cluster_deltas = delta_sorted[sl]
            cluster_thresh = thresh[sl]
            cluster_r = float(cluster_R[offset])

            # Check if any inter-event gap or gap to dx is below threshold
            #can in theory also be removed entirely
            if n == 1:
                gap_to_dx = cluster_r - cluster_deltas[0]
                needs_fix = (cluster_deltas[0] < cluster_thresh[0]).item() or \
                            (gap_to_dx < cluster_thresh[0]).item()
            else:
                inter_gaps = cluster_deltas[1:] - cluster_deltas[:-1]
                gap_to_dx = cluster_r - cluster_deltas[-1]
                needs_fix = (cluster_deltas[0] < cluster_thresh[0]).item() or \
                            (inter_gaps < cluster_thresh[1:]).any().item() or \
                            (gap_to_dx < cluster_thresh[-1]).item()
            if not needs_fix:
                offset += n
                continue
            #until here could be deleted, but dont saves time

            # Forward: enforce min gap from left
            fwd = torch.empty_like(cluster_deltas)
            fwd[0] = torch.maximum(cluster_deltas[0], cluster_thresh[0])
            for j in range(1, n):
                gap = cluster_deltas[j] - fwd[j - 1]
                gap = torch.maximum(gap, cluster_thresh[j])
                fwd[j] = fwd[j - 1] + gap
            
            # Check gap from last placed to dx_token
            gap_to_dx = cluster_r - float(fwd[n - 1])
            if gap_to_dx < float(cluster_thresh[n - 1]):
                # Backward: push back from right wall
                placed = torch.empty_like(cluster_deltas)
                placed[n - 1] = cluster_r - cluster_thresh[n - 1]
                for j in range(n - 2, -1, -1):
                    max_pos = placed[j + 1] - cluster_thresh[j + 1]
                    placed[j] = torch.minimum(fwd[j], max_pos)
                    placed[j] = torch.maximum(placed[j], cluster_thresh[j])
                new_delta_sorted[sl] = placed
            else:
                new_delta_sorted[sl] = fwd
                
            offset += n
            
        # ── Unsort ──
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(len(order), device=order.device)
        new_delta = new_delta_sorted[inv_order]
        
        # ── Displacement stats ──
        delta_diff = (new_delta - delta).abs()
        displaced_mask = delta_diff > 1e-6
        total_displaced_tokens += int(displaced_mask.sum().item())
        if displaced_mask.any():
            all_displacements.append(delta_diff[displaced_mask])
            
        # ── Write back ──
        new_times = tl_syn + new_delta
        syn_positions = torch.where(is_syn_b)[0]
        age_new[b, syn_positions] = new_times.to(age.dtype)
        age_pre_clamp[b, syn_positions] = (tl_syn + delta_pre_clamp).to(age.dtype)  # ← for logging the pre_clamp inter token times
        
    # ── Aggregate stats ──
    if all_displacements:
        all_disp = torch.cat(all_displacements)
        mean_displacement = all_disp.mean().item()
        max_displacement = all_disp.max().item()
    else:
        mean_displacement = 0.0
        max_displacement = 0.0
    if all_cluster_sizes:
        all_sizes = torch.cat(all_cluster_sizes)
        all_Rs = torch.cat(all_cluster_Rs)
        max_cluster_size = int(all_sizes.max().item())
        mean_cluster_size = float(total_syn_tokens) / float(total_clusters) if total_clusters > 0 else 0.0
        mean_cluster_R = all_Rs.float().mean().item()
        max_cluster_R = all_Rs.float().max().item()
    else:
        max_cluster_size = 0
        mean_cluster_size = 0.0
        mean_cluster_R = 0.0
        max_cluster_R = 0.0
    stats = CompressionStats(
        compressed_clusters=total_compressed_clusters,
        total_clusters=total_clusters,
        compressed_tokens=total_compressed_tokens,
        total_tokens=total_syn_tokens,
        displaced_tokens=total_displaced_tokens,
        total_synthetic_tokens=total_syn_tokens,
        mean_displacement=mean_displacement,
        max_displacement=max_displacement,
        mean_cluster_size=(
            float(total_syn_tokens) / float(total_clusters)
            if total_clusters > 0 else 0.0
        ),
        mean_cluster_R=mean_cluster_R,
        max_cluster_size=max_cluster_size,
        max_cluster_R=max_cluster_R,
        age_pre_clamp=age_pre_clamp,
    )
    return age_new, stats

@torch.no_grad()
def prepare_batch(
    model: nn.Module,
    idx: torch.Tensor,
    age: torch.Tensor,
    dx_token: int,
    whitelist: list[int] | None = None,
    mode: str | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Called before each training/eval forward pass.
    Reassigns synthetic times and re-sorts by time.
    """
    
    if dx_token is None:
        return idx, age
        
    age, stats = reassign_synthetic_times(
        model=model,
        idx=idx,
        age=age,
        dx_token=dx_token,
        whitelist=whitelist,
        mode=mode,
        generator=generator,
    )

    sort_idx = torch.argsort(age, dim=1, stable=True)
    idx = torch.gather(idx, 1, sort_idx)
    age = torch.gather(age, 1, sort_idx)

    return idx, age, stats