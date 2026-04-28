# delphi/model/tiebreaker.py
from dataclasses import dataclass
from typing import Optional
import math
import torch
import itertools
import torch.nn as nn

@dataclass
class IntervalInfo:
    is_synthetic: torch.Tensor   
    t_left:       torch.Tensor   
    t_right:      torch.Tensor   
    rate_src:     torch.Tensor   
    interval_id:  torch.Tensor   


@dataclass
class CompressionStats:
    compressed_clusters:    int   = 0
    total_clusters:         int   = 0
    compressed_tokens:      int   = 0
    total_tokens:           int   = 0
    displaced_tokens:       int   = 0
    total_synthetic_tokens: int   = 0
    mean_displacement:      float = 0.0
    max_displacement:       float = 0.0
    mean_cluster_size:      float = 0.0
    mean_cluster_R:         float = 0.0
    max_cluster_size:       int   = 0
    max_cluster_R:          float = 0.0
    age_pre_clamp: Optional[torch.Tensor] = None
    
    order_pairs_raw:      int = 0   
    order_correct_raw:    int = 0   
    order_pairs_final:    int = 0   
    order_correct_final:  int = 0   
    order_clusters:       int = 0   

RATE_BASED_MODES = {
    "uniform",
    "sampling",
    "deterministic",
    "autoregressive_sam",
    "autoregressive_det",
    "autoregressive_one_arg",
    "autoregressive_one_samp",
    "autoregressive_token_arg",
    "autoregressive_token_sam",
}
ALL_MODES        = {
    "place_left",
    "uniform",
    "uniform_randorder",
    "sampling",
    "deterministic",
    "random",
    "original",
    "dx_only",
    "autoregressive_sam",
    "autoregressive_det",
    "autoregressive_one_arg",
    "autoregressive_one_samp",
    "autoregressive_token_arg",
    "autoregressive_token_sam",
}
class TieBreaker:

    def __init__(
        self,
        mode: str,
        model: nn.Module | None = None,
        dx_token:    int | None = None,
        t_min_inter: float = 0.01,
        diagnostics: bool = False,
        generator: torch.Generator | None = None,
        n_heatmap: int = 8,
    ):
        if mode not in ALL_MODES:
            raise ValueError(
                f"Unknown TieBreaker mode={mode!r}. Must be one of {sorted(ALL_MODES)}"
            )

        if model is not None:
            if hasattr(model, "module"):      
                model = model.module
            if hasattr(model, "_orig_mod"):   
                model = model._orig_mod

        if mode in RATE_BASED_MODES and model is None:
            raise ValueError(
                f"TieBreaker mode={mode!r} requires a model reference "
                f"(model must not be None)."
            )
            
        if mode != "original" and dx_token is None:
            raise ValueError(
                f"TieBreaker mode={mode!r} requires dx_token to be set."
            )

        self.mode        = mode
        self.model       = model
        self.dx_token    = dx_token
        self.t_min_inter = float(t_min_inter)
        self.diagnostics = bool(diagnostics)
        self.generator   = generator
        self.n_heatmap   = int(n_heatmap)

    @torch.no_grad()
    def __call__(
        self,
        idx:      torch.Tensor,   
        age:      torch.Tensor,   
        whitelist: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, CompressionStats | dict | None]:

        if self.mode in {"original", "dx_only"} or self.dx_token is None:
            return idx, age, None
        
        if self.mode in {
            "autoregressive_sam",
            "autoregressive_det",
            "autoregressive_one_arg",
            "autoregressive_one_samp",
            "autoregressive_token_arg",
            "autoregressive_token_sam",
        }:
            idx2, age2, stats, info2, logits = self._reassign_autoregressive(
                idx=idx, age=age, whitelist=whitelist
            )
        else:
            idx2, age2, stats, info2, logits = self._reassign(
                idx=idx, age=age, whitelist=whitelist
            )

        if not self.diagnostics:
            return idx2, age2, None

        diag = self._compute_diagnostics(
            idx=idx2,
            age=age2,
            rates=logits,
            info=info2,
            stats=stats,
        )
        return idx2, age2, diag

    @staticmethod
    @torch.no_grad()
    def _identify_intervals(
        idx:      torch.Tensor,
        age:      torch.Tensor,
        dx_token: int,
        whitelist: list[int] | None = None,
    ) -> IntervalInfo:

        B, L = idx.shape
        device = idx.device
        

        is_pad          = idx == 0
        is_dx           = idx == dx_token
        is_whitelisted  = torch.zeros_like(idx, dtype=torch.bool)
        if whitelist is not None:
            wl_t = torch.tensor(whitelist, device=device, dtype=idx.dtype)
            is_whitelisted = torch.isin(idx, wl_t)
    
        is_non_synthetic = is_pad | is_dx | is_whitelisted
        is_synthetic     = ~is_non_synthetic

        INF_POS   = L
        positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L)

        right_dx_pos = torch.where(is_dx, positions, INF_POS)

        right_dx_pos = torch.cummin(right_dx_pos.flip(1), dim=1)[0].flip(1) # (B, L)

        right_dx_pos_clamped = torch.clamp(right_dx_pos, max=L - 1)
        t_right      = torch.gather(age, 1, right_dx_pos_clamped)

        no_right_dx  = right_dx_pos >= L
        t_right[no_right_dx] = -1e4

        MINUS_ONE    = -1
        left_src_pos = torch.where(is_non_synthetic & ~is_pad, positions, MINUS_ONE)
        left_src_pos = torch.cummax(left_src_pos, dim=1)[0]
        left_src_pos_clamped = torch.clamp(left_src_pos, min=0)
        t_left   = torch.gather(age, 1, left_src_pos_clamped)
        no_left  = left_src_pos < 0
        t_left[no_left] = -1e4

        is_synthetic = is_synthetic & ~no_right_dx & ~no_left & (t_right > t_left)

        interval_id = torch.where(
            is_synthetic,
            right_dx_pos_clamped,
            torch.full_like(right_dx_pos, -1),
        )
        rate_src = left_src_pos_clamped

        return IntervalInfo(
            is_synthetic=is_synthetic,
            t_left=t_left,
            t_right=t_right,
            rate_src=rate_src,
            interval_id=interval_id,
        )


    @torch.no_grad()
    def _compute_interval_rates(
        self,
        idx: torch.Tensor,
        age: torch.Tensor,
    ) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError(
                "TieBreaker._compute_interval_rates: model is None. "
                f"mode={self.mode!r} requires a model."
            )

        model = self.model
        was_training = model.training
        model.eval()
        try:
            outputs, _, _ = model(idx, age)
            if "logits" not in outputs:
                raise NotImplementedError(
                    "TieBreaker rate computation requires lm_head "
                    "(loss in {'default', 'homo_poisson', 'homo_cluster_poisson'})."
                )
            return outputs["logits"]
        finally:
            if was_training:
                model.train()

    @staticmethod
    @torch.no_grad()
    def _cluster_starts(counts: torch.Tensor) -> torch.Tensor:
        # counts: (C,) int64/long
        starts = torch.zeros_like(counts, dtype=torch.long)
        if counts.numel() > 1:
            starts[1:] = torch.cumsum(counts[:-1], dim=0)
        return starts
    
    @staticmethod
    @torch.no_grad()
    def _index_within_cluster(counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = counts.device
        C = int(counts.numel())
        if C == 0:
            return (
                torch.empty((0,), device=device, dtype=torch.long),
                torch.empty((0,), device=device, dtype=torch.long),
                torch.empty((0,), device=device, dtype=torch.long),
            )
        starts = TieBreaker._cluster_starts(counts)
        cid = torch.repeat_interleave(torch.arange(C, device=device), counts)
        pos = torch.arange(int(counts.sum().item()), device=device)
        k0 = pos - starts[cid]
        return k0, cid, starts
    
    
    @torch.no_grad()
    def _compute_deltas(
        self,
        *,
        lam:    torch.Tensor | None,   
        R:      torch.Tensor,          
        counts: torch.Tensor,          
        device: torch.device,
        dtype:  torch.dtype,
    ) -> torch.Tensor:
        
        N = int(R.numel())
        if N == 0:
            return R.new_empty((0,))
    
        EPS = 0.0
      
        if self.mode is None:
            assert self.mode is not None, "select a mode for training"
        
        if self.mode in {"sampling", "deterministic"}:
            assert lam is not None, "lam required for sampling/deterministic modes"
            lam_safe = lam.clamp(min=1e-12)
            
            a = EPS #only relevant for sampling the determinitic always uses a = 0.
            b_bound = (R - EPS).clamp(min=2 * EPS)

            if self.mode == "sampling":
                F_a = -torch.expm1(-lam_safe * a)
                F_b = -torch.expm1(-lam_safe * b_bound)
                
                u = torch.rand(
                    lam_safe.shape,
                    dtype=lam_safe.dtype,
                    device=lam_safe.device,
                    generator=self.generator,
                )
                
                log_inner = torch.log1p(-u * F_b)
                log_inner = torch.clamp(log_inner, max=-1e-30)   # guard against exact 0
                delta     = -log_inner / lam_safe
                delta     = torch.clamp(delta, min=float(EPS))
                delta     = torch.minimum(delta, b_bound)
                
            if self.mode == "deterministic":
                lam64 = lam_safe.to(torch.float64)
                R64   = b_bound.to(torch.float64)

                x = lam64 * R64  # float64 because of float precision errors

                expm1_x = torch.expm1(x)
                mean_closed = (1.0 / lam64) - (R64 / expm1_x.clamp(min=1e-30))

                # Series for small x
                x2 = x * x
                x3 = x2 * x
                mean_series = R64 * (0.5 - (x / 12.0) + (x3 / 720.0))

                use_series = x.abs() < float(1e-20) #can also choose lower 
                delta64 = torch.where(use_series, mean_series, mean_closed)

                delta64 = delta64.clamp(min=float(EPS))
                delta64 = torch.minimum(delta64, R64)
                
                delta = delta64.to(lam_safe.dtype)
            
            a_t = torch.tensor(EPS, device=delta.device, dtype=delta.dtype)
            
            return delta.clamp(min=a_t, max=b_bound)
    
        if self.mode == "random":
            u = torch.rand((N,), device=device, dtype=dtype, generator=self.generator)
            return u * R

        if self.mode == "uniform_randorder":
            k0, cid, starts = self._index_within_cluster(counts)
            c = counts[cid].to(dtype=dtype)
        
            N = k0.numel()
            device = k0.device
            u = torch.rand((N,), device=device, generator=self.generator)
                
            order_u = u.argsort(stable=True)                  
            order_c = cid[order_u].argsort(stable=True)       
            perm = order_u[order_c]                           
        
            rank = torch.empty(N, device=device, dtype=torch.long)
            rank[perm] = torch.arange(N, device=device)
        
            k = (rank - starts[cid] + 1).to(dtype=dtype)     
            
            return k * R / (c + 1.0)
            
    
        if self.mode == "uniform":
            k0, cid, starts = self._index_within_cluster(counts)
            c = counts[cid].to(dtype=dtype)
            
            assert lam is not None, "lam required for uniform mode"
            if lam is not None:

                N = int(lam.numel())
                neg_lam = -lam  # (N,)
                
                od = neg_lam.argsort(stable=True)                  
                oc = cid[od].argsort(stable=True)                  
                rate_order = od[oc]                                
                
                rank = torch.empty(N, device=lam.device, dtype=torch.long)
                rank[rate_order] = torch.arange(N, device=lam.device, dtype=torch.long)
                
                k = (rank - starts[cid] + 1).to(dtype=dtype)      
            else:
                k = (k0 + 1).to(dtype=dtype) 

            return k * R / (c + 1.0)

    if self.mode == "place_left":

        k0, cid, starts = self._index_within_cluster(counts)  
        k = (k0 + 1).to(dtype=dtype)                          

        tmin = torch.tensor(float(self.t_min_inter), device=device, dtype=dtype)
        delta = k * tmin

        return torch.minimum(delta, R)
    
        raise ValueError(f"_compute_deltas: unhandled mode={self.mode!r}")


    @staticmethod
    @torch.no_grad()
    def _audit_logit_order(
        *,
        lam_s:      torch.Tensor,   
        delta_s:    torch.Tensor,   
        new_delta_s: torch.Tensor,  
        counts:     torch.Tensor,   
    ) -> tuple[int, int, int, int, int]:
        
        pairs_raw      = 0
        correct_raw    = 0
        pairs_final    = 0
        correct_final  = 0
        clusters_checked = 0

        starts = TieBreaker._cluster_starts(counts.to(torch.long))
        for ci in range(int(counts.numel())):
            n = int(counts[ci].item())
            if n <= 2:
                continue
            clusters_checked += 1
            off = int(starts[ci].item())
            sl  = slice(off, off + n)

            lam_cl    = lam_s[sl].tolist()
            d_raw_cl  = delta_s[sl].tolist()
            d_fin_cl  = new_delta_s[sl].tolist()

            for i, j in itertools.combinations(range(n), 2):
                pairs_raw += 1
                if lam_cl[i] >= lam_cl[j]:
                    correct_raw += 1

                di, dj = d_fin_cl[i], d_fin_cl[j]
                if abs(di - dj) < 1e-9:
                    continue
                pairs_final += 1
                earlier_lam = lam_cl[i] if di <= dj else lam_cl[j]
                later_lam   = lam_cl[j] if di <= dj else lam_cl[i]
                if earlier_lam >= later_lam:
                    correct_final += 1

        return pairs_raw, correct_raw, pairs_final, correct_final, clusters_checked

    @torch.no_grad()
    def _forward_backward(
        self,
        *,
        delta_sorted: torch.Tensor,   
        R_sorted:     torch.Tensor,   
        counts:       torch.Tensor,   
    ) -> tuple[torch.Tensor, int, int, int]:
        
        N = int(delta_sorted.numel())
        C = int(counts.numel())
        if N == 0 or C == 0:
            return delta_sorted, 0, 0, 0
    
        device = delta_sorted.device
        dtype = delta_sorted.dtype
        t_min = float(self.t_min_inter)
    
        starts = self._cluster_starts(counts)       
        R_cluster = R_sorted[starts]               
        n_tokens = counts.to(dtype=dtype)          
        n_gaps = n_tokens + 1.0                    
    
        fits_cluster = (t_min * n_gaps) <= R_cluster
        thresh_cluster = torch.where(
            fits_cluster,
            torch.full_like(R_cluster, t_min),
            R_cluster / n_gaps,
        )                                          
    
        thresh = thresh_cluster.repeat_interleave(counts)  
    
        n_compressed_clusters = int((~fits_cluster).sum().item())
        compressed_token_mask = (~fits_cluster).repeat_interleave(counts)
        n_compressed_tokens = int(compressed_token_mask.sum().item())
    
        new_delta = delta_sorted.clone()
    
        off = 0
        for c in counts.tolist():
            n = int(c)
            sl = slice(off, off + n)
            cd = delta_sorted[sl]
            ct = thresh[sl]
            cr = float(R_sorted[off].item())
    
            fwd = torch.empty_like(cd)
            fwd[0] = torch.maximum(cd[0], ct[0])
            for j in range(1, n):
                gap = torch.maximum(cd[j] - fwd[j - 1], ct[j])
                fwd[j] = fwd[j - 1] + gap
    
            if (cr - float(fwd[-1].item())) < float(ct[-1].item()):
                placed = torch.empty_like(cd)
                placed[-1] = cr - ct[-1]
                for j in range(n - 2, -1, -1):
                    placed[j] = torch.maximum(
                        torch.minimum(fwd[j], placed[j + 1] - ct[j + 1]),
                        ct[j],
                    )
                new_delta[sl] = placed
            else:
                new_delta[sl] = fwd
    
            off += n
    
        displaced_mask = (new_delta - delta_sorted).abs() > 1e-6
        n_displaced = int(displaced_mask.sum().item())
        return new_delta, n_compressed_clusters, n_compressed_tokens, n_displaced
    
    @torch.no_grad()
    def _reassign(
        self,
        *,
        idx:       torch.Tensor,            
        age:       torch.Tensor,            
        whitelist: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, CompressionStats, "IntervalInfo", torch.Tensor]:

        info = self._identify_intervals(idx, age, dx_token=self.dx_token, whitelist=whitelist)
        is_syn = info.is_synthetic  # (B,L)
        B, L = idx.shape
        device, dtype = idx.device, age.dtype
        
        needs_rates = self.mode in {"sampling", "deterministic", "uniform"}
        if needs_rates and is_syn.any():
            logits = self._compute_interval_rates(idx, age)  # (B,L,V)
        else:
            logits = torch.empty((B, L, 0), device=device, dtype=age.dtype)
    
        def _permute_info(info, sort_idx):
            return type(info)(
                is_synthetic=torch.gather(info.is_synthetic, 1, sort_idx),
                t_left=torch.gather(info.t_left, 1, sort_idx),
                t_right=torch.gather(info.t_right, 1, sort_idx),
                rate_src=torch.gather(info.rate_src, 1, sort_idx),
                interval_id=torch.gather(info.interval_id, 1, sort_idx),
            )
    
        if not is_syn.any():
            sort_idx = torch.argsort(age, dim=1, stable=True)
            return (
                torch.gather(idx, 1, sort_idx),
                torch.gather(age, 1, sort_idx),
                CompressionStats(),
                _permute_info(info, sort_idx),
                logits,
            )
    
        b_idx, s_idx = torch.where(is_syn)                 
        iid_flat = info.interval_id[b_idx, s_idx].to(torch.long)  
        tl_flat  = info.t_left[b_idx, s_idx]               
        tr_flat  = info.t_right[b_idx, s_idx]              
        R_flat   = (tr_flat - tl_flat).clamp(min=0.0)      
        idx_flat = idx[b_idx, s_idx]                       

        
        lam_flat = None
        if self.mode in {"sampling", "deterministic", "uniform"}:
            rate_src_flat = info.rate_src[b_idx, s_idx]    
            src_logits = logits[b_idx, rate_src_flat, :]   
            tok_logits = src_logits.gather(1, idx_flat.unsqueeze(-1)).squeeze(-1)  
            lam_flat = torch.exp(tok_logits).clamp(min=1e-12)  
    
        N = int(iid_flat.numel())
    
        order1 = iid_flat.argsort(stable=True)
        order2 = b_idx[order1].argsort(stable=True)
        order_cluster = order1[order2]
    
        b_c   = b_idx[order_cluster]
        iid_c = iid_flat[order_cluster]
        tl_c  = tl_flat[order_cluster]
        R_c   = R_flat[order_cluster]
        lam_c = lam_flat[order_cluster] if lam_flat is not None else None
        s_c   = s_idx[order_cluster]
    
        same_prev = (b_c[1:] == b_c[:-1]) & (iid_c[1:] == iid_c[:-1])
        start = torch.ones((N,), device=device, dtype=torch.bool)
        start[1:] = ~same_prev
        cluster_id = start.cumsum(0) - 1                   
        counts = torch.bincount(cluster_id)                
        C = int(counts.numel())

        delta_raw = self._compute_deltas(
            lam=lam_c,
            R=R_c,
            counts=counts,
            device=device,
            dtype=dtype,
        )                                                  
    
        od = delta_raw.argsort(stable=True)
        oc = cluster_id[od].argsort(stable=True)
        order = od[oc]
    
        delta_s = delta_raw[order]
        R_s     = R_c[order]
        tl_s    = tl_c[order]
        b_s     = b_c[order]
        s_s     = s_c[order]
        lam_s   = lam_c[order] if lam_c is not None else None
    
        
        age_pre = age.clone()
        age_pre[b_s, s_s] = (tl_s + delta_s).to(dtype)
    
        new_delta_s, n_comp_cl, n_comp_tok, n_disp = self._forward_backward(
            delta_sorted=delta_s,
            R_sorted=R_s,
            counts=counts,
        )

        ord_pairs_raw = ord_correct_raw = 0
        ord_pairs_fin = ord_correct_fin = 0
        ord_clusters  = 0
        if self.diagnostics and lam_s is not None:
            (
                ord_pairs_raw,
                ord_correct_raw,
                ord_pairs_fin,
                ord_correct_fin,
                ord_clusters,
            ) = self._audit_logit_order(
                lam_s=lam_s,
                delta_s=delta_s,
                new_delta_s=new_delta_s,
                counts=counts,
            )
    
        age_new = age.clone()
        age_new[b_s, s_s] = (tl_s + new_delta_s).to(dtype)
    
        sort_idx = torch.argsort(age_new, dim=1, stable=True)
        idx2 = torch.gather(idx, 1, sort_idx)
        age2 = torch.gather(age_new, 1, sort_idx)
        info2 = _permute_info(info, sort_idx)
    
        logits2 = logits
        if logits.numel() > 0:
            logits2 = torch.gather(logits, 1, sort_idx.unsqueeze(-1).expand_as(logits))
    
        diff = (new_delta_s - delta_s).abs()
        displaced_mask = diff > 1e-6
        if displaced_mask.any():
            mean_disp = diff[displaced_mask].mean().item()
            max_disp  = diff[displaced_mask].max().item()
        else:
            mean_disp = 0.0
            max_disp  = 0.0
    
        starts = self._cluster_starts(counts.to(torch.long))
        R_per_cluster = R_s[starts] if C > 0 else R_s.new_empty((0,))
    
        stats = CompressionStats(
            compressed_clusters=n_comp_cl,
            total_clusters=C,
            compressed_tokens=n_comp_tok,
            total_tokens=N,
            displaced_tokens=n_disp,
            total_synthetic_tokens=N,
            mean_displacement=mean_disp,
            max_displacement=max_disp,
            mean_cluster_size=(N / C) if C > 0 else 0.0,
            mean_cluster_R=R_per_cluster.float().mean().item() if C > 0 else 0.0,
            max_cluster_size=int(counts.max().item()) if C > 0 else 0,
            max_cluster_R=R_per_cluster.float().max().item() if C > 0 else 0.0,
            age_pre_clamp=age_pre,
            order_pairs_raw=ord_pairs_raw,
            order_correct_raw=ord_correct_raw,
            order_pairs_final=ord_pairs_fin,
            order_correct_final=ord_correct_fin,
            order_clusters=ord_clusters,
        )
    
        return idx2, age2, stats, info2, logits2
    
    @torch.no_grad()
    def _fb_clamp_one_cluster(
        self,
        *,
        deltas: torch.Tensor,   
        R: float,               
    ) -> torch.Tensor:

        n = int(deltas.numel())
        if n == 0:
            return deltas
    
        device = deltas.device
        dtype  = deltas.dtype
        t_min  = float(self.t_min_inter)
    
        order = deltas.argsort(stable=True)
        inv   = torch.empty_like(order)
        inv[order] = torch.arange(n, device=device)
    
        d = deltas[order].clone()
    
        n_gaps = n + 1
        if t_min * n_gaps <= R:
            thr = t_min
        else:
            thr = R / n_gaps
    
        thr_t = torch.tensor(thr, device=device, dtype=dtype)
        R_t   = torch.tensor(R,   device=device, dtype=dtype)
    
        fwd = torch.empty_like(d)
        fwd[0] = torch.maximum(d[0], thr_t)
        for j in range(1, n):
            fwd[j] = torch.maximum(d[j], fwd[j - 1] + thr_t)
    
        if (R_t - fwd[-1]) < thr_t:
            placed = torch.empty_like(d)
            placed[-1] = R_t - thr_t
            for j in range(n - 2, -1, -1):
                placed[j] = torch.maximum(
                    torch.minimum(fwd[j], placed[j + 1] - thr_t),
                    thr_t,
                )
            d2 = placed
        else:
            d2 = fwd
    
        return d2[inv]

    @torch.no_grad()
    def _time_sort_batch(
        self,
        idx_u: torch.Tensor,      
        age_u: torch.Tensor,      
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        U, L = idx_u.shape
        
        sort_idx = torch.argsort(age_u, dim=1, stable=True)
        idx_s    = torch.gather(idx_u, 1, sort_idx)
        age_s    = torch.gather(age_u, 1, sort_idx)
    
        inv_idx = torch.empty_like(sort_idx)
        ar = torch.arange(L, device=idx_u.device).unsqueeze(0).expand(U, L)
        inv_idx.scatter_(1, sort_idx, ar)
        return idx_s, age_s, sort_idx, inv_idx

    
    @torch.no_grad()
    def _reassign_autoregressive(
        self,
        *,
        idx:       torch.Tensor,
        age:       torch.Tensor,
        whitelist: list[int] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, CompressionStats, "IntervalInfo", torch.Tensor]:
    
        info = self._identify_intervals(
            idx, age, dx_token=self.dx_token, whitelist=whitelist
        )
        is_syn = info.is_synthetic
        B, L   = idx.shape
        device, dtype = idx.device, age.dtype
        EPS = 0.0
    
        def _permute_info(inf, si):
            return type(inf)(
                is_synthetic=torch.gather(inf.is_synthetic, 1, si),
                t_left=torch.gather(inf.t_left,       1, si),
                t_right=torch.gather(inf.t_right,      1, si),
                rate_src=torch.gather(inf.rate_src,    1, si),
                interval_id=torch.gather(inf.interval_id, 1, si),
            )
    
        empty_logits = torch.empty((B, L, 0), device=device, dtype=dtype)
    
        if not is_syn.any():
            sort_idx = torch.argsort(age, dim=1, stable=True)
            return (
                torch.gather(idx, 1, sort_idx),
                torch.gather(age, 1, sort_idx),
                CompressionStats(),
                _permute_info(info, sort_idx),
                empty_logits,
            )
    
        t_min   = self.t_min_inter
        age_new = age.clone()
    
        b_syn_all, s_syn_all = torch.where(is_syn)
        age_new[b_syn_all, s_syn_all] = info.t_right[b_syn_all, s_syn_all]
    
        b_syn, s_syn = torch.where(is_syn)
        iid_syn      = info.interval_id[b_syn, s_syn]
        cluster_keys = b_syn * (L + 1) + iid_syn
        unique_keys  = torch.unique(cluster_keys)
    
        clusters_by_seq = {b: [] for b in range(B)}
    
        for key in unique_keys.tolist():
            b   = int(key) // (L + 1)
            iid = int(key) %  (L + 1)
            mask = (b_syn == b) & (iid_syn == iid)
            pos  = s_syn[mask]
            pos, ordp = pos.sort()
            tok  = idx[b, pos]
            tl   = float(info.t_left[b,  pos[0]].item())
            tr   = float(info.t_right[b, pos[0]].item())
            qp   = int(info.rate_src[b,  pos[0]].item())
            n_tok = int(pos.numel())
            clusters_by_seq[b].append(dict(
                b=b, pos=pos, tok=tok, tl=tl, tr=tr,
                query_orig=qp,
                unplaced=torch.ones(n_tok, dtype=torch.bool, device=device),
                cur_tl=tl,
                delta_prop=torch.full((n_tok,), float("nan"), device=device, dtype=dtype),
            ))
    
        for b in range(B):
            clusters_by_seq[b].sort(key=lambda c: c["tl"])
    
        all_clusters = [c for b in range(B) for c in clusters_by_seq[b]]
        total_clusters = len(all_clusters)
        total_tokens   = sum(int(c["pos"].numel()) for c in all_clusters)
        compressed_cl  = 0
        compressed_tok = 0
        displaced_tok  = 0
    
        for c in all_clusters:
            n = int(c["pos"].numel())
            R = c["tr"] - c["tl"]
            if t_min * (n + 1) > R:
                compressed_cl  += 1
                compressed_tok += n
    
        max_clusters_per_seq = max(len(clusters_by_seq[b]) for b in range(B))
    
        for wave in range(max_clusters_per_seq):
    
            wave_clusters = []
            for b in range(B):
                if wave < len(clusters_by_seq[b]):
                    wave_clusters.append(clusters_by_seq[b][wave])
    
            if not wave_clusters:
                break
    
            max_steps = max(int(c["unplaced"].sum().item()) for c in wave_clusters)
    
            for step in range(max_steps):
    
                active = [c for c in wave_clusters
                          if int(c["unplaced"].sum().item()) > 0]
                if not active:
                    break
    
                active_b = [c["b"] for c in active]
    
                unique_b_t, inverse = torch.unique(
                    torch.tensor(active_b, device=device, dtype=torch.long),
                    return_inverse=True,
                )
    
                fwd_idx_orig = idx[unique_b_t]        
                fwd_age_orig = age_new[unique_b_t]    

                fwd_idx, fwd_age, sort_idx_u, inv_idx_u = self._time_sort_batch(
                    fwd_idx_orig, fwd_age_orig
                )
    
                model        = self.model
                was_training = model.training
                model.eval()
                try:
                    outputs, _, _ = model(fwd_idx, fwd_age)
                finally:
                    if was_training:
                        model.train()
    
                logits_batch = outputs["logits"] 
    
                for ai, c in enumerate(active):
                    row         = int(inverse[ai].item())
                    q_orig      = int(c["query_orig"])
                    q_sorted    = int(inv_idx_u[row, q_orig].item())
                    logits_here = logits_batch[row, q_sorted, :]   
    
                    unplaced_idx  = torch.where(c["unplaced"])[0]
                    unplaced_toks = c["tok"][unplaced_idx]
                    rates         = torch.exp(logits_here[unplaced_toks])   
                    n_left        = int(unplaced_idx.numel())

                    remaining_R = float(c["tr"] - c["cur_tl"])
                    R_avail     = max(remaining_R, 0.0)

                    def _sample_trunc_exp(lam: torch.Tensor | float, R_avail: float) -> float:
                        if isinstance(lam, torch.Tensor):
                            lam_f = float(lam.clamp(min=1e-12).item())
                        else:
                            lam_f = float(max(lam, 1e-12))
                        if R_avail <= 0.0:
                            return 0.0
                        x  = lam_f * R_avail
                        Fb = -math.expm1(-x)  
                        u  = float(torch.rand(1, device=self.generator.device, generator=self.generator).item())
                        inner = math.log1p(-u * Fb)
                        inner = min(inner, -1e-300)
                        d = min(-inner / lam_f, R_avail)
                        return float(d)

                    lam_total = rates.sum().clamp(min=1e-12)
                    

                    if self.mode in ("autoregressive_one_arg", "autoregressive_one_samp"):
                        
                            R_avail_t = rates.new_tensor(R_avail)              
                            lam_t     = lam_total.unsqueeze(0).expand(n_left)  
                            R_t       = R_avail_t.expand(n_left)              
    
                            F_b = -torch.expm1(-lam_t * R_t)                 
                            u   = torch.rand(n_left, dtype=lam_t.dtype,
                                             device=lam_t.device,
                                             generator=self.generator)
                            log_inner  = torch.log1p(-u * F_b)
                            log_inner  = log_inner.clamp(max=-1e-30)
                            t_samples  = (-log_inner / lam_t).clamp(min=float(EPS))
                            t_samples  = torch.minimum(t_samples, R_t)

                        
                            t_sorted, _ = t_samples.sort()
    
                            if self.mode == "autoregressive_one_arg":
                                rank = rates.argsort(descending=True)         
    
                            else:  # autoregressive_one_samp
                                rates64 = rates.double().clamp(min=1e-12)
                                R64 = R_avail_t.double()
                                F_i = -torch.expm1(-rates64 * R64)   
                                u = torch.rand(n_left, dtype=torch.float64, device=rates.device, generator=self.generator)
                                x = (u * F_i).clamp(max=1 - 1e-15)   
                                t_token_i = (-torch.log1p(-x) / rates64).to(rates.dtype)
                                rank = t_token_i.argsort()
                                
                            deltas        = torch.empty_like(t_sorted)
                            deltas[rank]  = t_sorted                             
                            
                            b = c["b"]
                            for local_i in range(n_left):
                                gi      = int(unplaced_idx[local_i].item())   
                                d       = float(deltas[local_i].item())
                                d       = max(min(d, R_avail), 0.0)
                                new_age = c["cur_tl"] + d
                                seq_pos = int(c["pos"][gi].item())
                                age_new[b, seq_pos] = new_age
                                c["delta_prop"][gi] = new_age - c["tl"]
                                if abs(new_age - float(age[b, seq_pos].item())) > 1e-6:
                                    displaced_tok += 1

                            c["unplaced"][:] = False

                            R_cluster = float(c["tr"] - c["tl"])
                            assert torch.isfinite(c["delta_prop"]).all()
                            deltas_cl = self._fb_clamp_one_cluster(deltas=c["delta_prop"], R=R_cluster)
                            for gi in range(int(c["pos"].numel())):
                                seq_pos = int(c["pos"][gi].item())
                                age_new[b, seq_pos] = c["tl"] + float(deltas_cl[gi].item())
                            continue                    

                    
                    if self.mode in ("autoregressive_token_arg", "autoregressive_token_sam"):
                    
                            if n_left == 1:
                                chosen_local = 0
                            else:
                                if self.mode == "autoregressive_token_arg":
                                    chosen_local = int(rates.argmax().item())
                                else:
                                    R_avail_t = rates.new_tensor(R_avail)
                                    F_i = -torch.expm1(-rates * R_avail_t) 
                                    u_i = torch.rand(
                                        n_left, dtype=rates.dtype, device=rates.device,
                                        generator=self.generator
                                    )
                                    log_i = torch.log1p(-u_i * F_i).clamp(max=-1e-30)
                                    t_i   = (-log_i / rates.clamp(min=1e-12)).clamp(min=float(EPS))
                                    t_i   = torch.minimum(t_i, R_avail_t)
                                    chosen_local = int(t_i.argmin().item())
                    
                            chosen_idx = int(unplaced_idx[chosen_local].item())  
                    

                            delta = _sample_trunc_exp(lam_total, R_avail)
                            delta = float(max(delta, 1e-7))
                            delta = float(min(delta, R_avail)) if R_avail > 0.0 else 0.0

                            new_age = c["cur_tl"] + delta
                            seq_pos = int(c["pos"][chosen_idx].item())
                            b       = c["b"]

                            age_new[b, seq_pos] = new_age
                            c["delta_prop"][chosen_idx] = new_age - c["tl"]

                            if abs(new_age - float(age[b, seq_pos].item())) > 1e-6:
                                displaced_tok += 1

                            c["unplaced"][chosen_idx] = False
                            c["cur_tl"]               = new_age
                            c["query_orig"]           = seq_pos

                            if int(c["unplaced"].sum().item()) == 0:
                                R_cluster = float(c["tr"] - c["tl"])
                                assert torch.isfinite(c["delta_prop"]).all()
                                deltas_cl = self._fb_clamp_one_cluster(deltas=c["delta_prop"], R=R_cluster)
                                for gi in range(int(c["pos"].numel())):
                                    seqp = int(c["pos"][gi].item())
                                    age_new[b, seqp] = c["tl"] + float(deltas_cl[gi].item())

                            continue

                        
                    best_local = int(rates.argmax().item())
                    best_idx   = int(unplaced_idx[best_local].item())
                    best_rate  = float(rates[best_local].item())
    
                    remaining_R = c["tr"] - c["cur_tl"]
                    R_avail     = max(float(remaining_R), 0.0)
    
                    lam = max(best_rate, 1e-12)
    
                    if self.mode == "autoregressive_det":
                        if R_avail <= 0.0:
                            delta = 0.0
                        else:
                            x = lam * R_avail
                            if x < 1e-4:
                                delta = R_avail * (0.5 - x/12.0 + (x**3)/720.0)
                            else:
                                denom = -math.expm1(-x)
                                eB    = math.exp(-x)
                                delta = (1.0 / lam) - (R_avail * eB) / denom
                            delta = float(max(min(delta, R_avail), 1e-7))
                    else:
                        delta = _sample_trunc_exp(lam, R_avail)
                        delta = float(max(delta, 1e-7))
    
                    new_age = c["cur_tl"] + delta
                    seq_pos = int(c["pos"][best_idx].item())
                    b       = c["b"]
    
                    age_new[b, seq_pos] = new_age
                    c["delta_prop"][best_idx] = new_age - c["tl"]
    
                    if abs(new_age - float(age[b, seq_pos].item())) > 1e-6:
                        displaced_tok += 1
    
                    c["unplaced"][best_idx] = False
                    c["cur_tl"]             = new_age
                    c["query_orig"]         = seq_pos

                    if int(c["unplaced"].sum().item()) == 0:
                        R_cluster = float(c["tr"] - c["tl"])
                        assert torch.isfinite(c["delta_prop"]).all()
                        deltas_cl = self._fb_clamp_one_cluster(deltas=c["delta_prop"], R=R_cluster)
                        for gi in range(int(c["pos"].numel())):
                            seqp = int(c["pos"][gi].item())
                            age_new[b, seqp] = c["tl"] + float(deltas_cl[gi].item())
    
        sort_idx = torch.argsort(age_new, dim=1, stable=True)
        idx2     = torch.gather(idx,     1, sort_idx)
        age2     = torch.gather(age_new, 1, sort_idx)
        info2    = _permute_info(info, sort_idx)
    
        stats = CompressionStats(
            compressed_clusters=compressed_cl,
            total_clusters=total_clusters,
            compressed_tokens=compressed_tok,
            total_tokens=total_tokens,
            displaced_tokens=displaced_tok,
            total_synthetic_tokens=total_tokens,
            mean_cluster_size=(total_tokens / total_clusters) if total_clusters > 0 else 0.0,
        )
   
        if self.diagnostics:
            logits2 = self._compute_interval_rates(idx2, age2)  

            is_syn2 = info2.is_synthetic
            if is_syn2.any():
                b_idx, s_idx = torch.where(is_syn2)
                iid_flat = info2.interval_id[b_idx, s_idx].to(torch.long)  
                tl_flat  = info2.t_left[b_idx, s_idx]
                tr_flat  = info2.t_right[b_idx, s_idx]
                R_flat   = (tr_flat - tl_flat).clamp(min=0.0)
                idx_flat = idx2[b_idx, s_idx]

                rate_src_flat = info2.rate_src[b_idx, s_idx]
                src_logits = logits2[b_idx, rate_src_flat, :]  
                tok_logits = src_logits.gather(1, idx_flat.unsqueeze(-1)).squeeze(-1)
                lam_flat = torch.exp(tok_logits).clamp(min=1e-12)  

                delta_flat = (age2[b_idx, s_idx] - tl_flat).clamp(min=0.0)

                N = int(iid_flat.numel())
                if N > 0:
                    order1 = iid_flat.argsort(stable=True)
                    order2 = b_idx[order1].argsort(stable=True)
                    order_cluster = order1[order2]

                    b_c   = b_idx[order_cluster]
                    iid_c = iid_flat[order_cluster]
                    lam_c = lam_flat[order_cluster]
                    d_c   = delta_flat[order_cluster]

                    same_prev = (b_c[1:] == b_c[:-1]) & (iid_c[1:] == iid_c[:-1])
                    start = torch.ones((N,), device=device, dtype=torch.bool)
                    start[1:] = ~same_prev
                    cluster_id = start.cumsum(0) - 1
                    counts = torch.bincount(cluster_id)

                    od = d_c.argsort(stable=True)
                    oc = cluster_id[od].argsort(stable=True)
                    order = od[oc]

                    lam_s = lam_c[order]
                    d_s   = d_c[order]

                    pr, cr, pf, cf, ncl = self._audit_logit_order(
                        lam_s=lam_s,
                        delta_s=d_s,
                        new_delta_s=d_s,
                        counts=counts,
                    )
                    stats.order_pairs_raw     = pr
                    stats.order_correct_raw   = cr
                    stats.order_pairs_final   = pf
                    stats.order_correct_final = cf
                    stats.order_clusters      = ncl
        else:
            logits2 = empty_logits

        return idx2, age2, stats, info2, logits2

    @torch.no_grad()
    def _compute_diagnostics(
        self,
        *,
        idx:   torch.Tensor,
        age:   torch.Tensor,
        rates: torch.Tensor,      
        info:  IntervalInfo,
        stats: CompressionStats,
    ) -> dict[str, torch.Tensor]:
        
        diag:   dict[str, torch.Tensor] = {}
        device = idx.device

        idx_src    = idx[:, :-1]
        age_src    = age[:, :-1]
        targets    = idx[:, 1:]
        targets_age = age[:, 1:]
        is_syn_src = info.is_synthetic[:, :-1]

        delta_t       = targets_age - age_src
        valid         = (idx_src != 0) & (targets != 0)
        real_and_valid = valid & ~is_syn_src
        syn_and_valid  = is_syn_src & (targets != 0)

        has_rates = rates.numel() > 0
        rates_src = rates[:, :-1, :] if has_rates else None

        if has_rates:
            diag["diagnostics/rate_mean"] = torch.exp(rates_src[idx_src != 0]).mean()
            diag["diagnostics/rate_max"]  = torch.exp(rates_src[idx_src != 0]).max()
        else:
            diag["diagnostics/rate_mean"] = torch.tensor(float("nan"), device=device)
            diag["diagnostics/rate_max"]  = torch.tensor(float("nan"), device=device)

        if has_rates:
            log_total = torch.logsumexp(rates_src, dim=-1)                 
            nonpad_src_mask = (idx_src != 0)
            diag["diagnostics/log_total_intensity_mean"] = log_total[nonpad_src_mask].mean()
            diag["diagnostics/log_total_intensity_max"]  = log_total[nonpad_src_mask].max()

            total = torch.exp(log_total).clamp(min=1e-12)
            diag["diagnostics/total_intensity_mean"] = total[nonpad_src_mask].mean()
            diag["diagnostics/total_intensity_max"]  = total[nonpad_src_mask].max()
        else:
            diag["diagnostics/log_total_intensity_mean"] = torch.tensor(float("nan"), device=device)
            diag["diagnostics/log_total_intensity_max"]  = torch.tensor(float("nan"), device=device)
            diag["diagnostics/total_intensity_mean"]     = torch.tensor(float("nan"), device=device)
            diag["diagnostics/total_intensity_max"]      = torch.tensor(float("nan"), device=device)


        diag["diagnostics/delta_t_real_mean"] = (
            delta_t[real_and_valid].mean()
            if real_and_valid.any()
            else torch.tensor(float("nan"), device=device)
        )
        
        PAD_TOKEN = 0
        if has_rates:
            pad_log_rate = rates_src[..., PAD_TOKEN]                 
            pad_rate = torch.exp(pad_log_rate)                       
            nonpad_src_mask = (idx_src != 0)
            diag["diagnostics/pad_rate_mean_allpos"] = pad_rate[nonpad_src_mask].mean()
            diag["diagnostics/pad_rate_max_allpos"]  = pad_rate[nonpad_src_mask].max()
            diag["diagnostics/pad_rate_median_allpos"] = pad_rate[nonpad_src_mask].median()
            total_rate = torch.exp(torch.logsumexp(rates_src, dim=-1))  
            diag["diagnostics/pad_rate_frac_of_total_mean"] = (
                (pad_rate / total_rate.clamp(min=1e-12))[nonpad_src_mask].mean()
            )
        else:
            for k in [
                "diagnostics/pad_rate_mean_allpos",
                "diagnostics/pad_rate_max_allpos",
                "diagnostics/pad_rate_median_allpos",
                "diagnostics/pad_rate_frac_of_total_mean",
            ]:
                diag[k] = torch.tensor(float("nan"), device=device)

        if is_syn_src.any():
            if has_rates:
                V          = rates_src.shape[-1]
                rate_src3d = info.rate_src[:, :-1].unsqueeze(-1).expand(-1, -1, V)
                src_rates  = torch.gather(rates_src, 1, rate_src3d)
                tok_rates  = torch.gather(src_rates, 2, idx_src.unsqueeze(-1)).squeeze(-1)
                lam_syn    = torch.exp(tok_rates[is_syn_src])

                diag["diagnostics/rate_syn_mean"]   = lam_syn.mean()
                diag["diagnostics/rate_syn_max"]    = lam_syn.max()
                diag["diagnostics/rate_syn_median"] = lam_syn.median()
            else:
                for k in ["diagnostics/rate_syn_mean", "diagnostics/rate_syn_max",
                          "diagnostics/rate_syn_median"]:
                    diag[k] = torch.tensor(float("nan"), device=device)

            t_left_src  = info.t_left[:, :-1]
            t_right_src = info.t_right[:, :-1]

            delta_from_left = age_src[is_syn_src] - t_left_src[is_syn_src]
            diag["diagnostics/delta_from_left_mean"]   = delta_from_left.mean()
            diag["diagnostics/delta_from_left_median"] = delta_from_left.median()
            diag["diagnostics/delta_from_left_min"]    = delta_from_left.min()

            interval_len = (t_right_src[is_syn_src] - t_left_src[is_syn_src]).clamp(min=1e-12)
            frac_to_right = (t_right_src[is_syn_src] - age_src[is_syn_src]) / interval_len
            diag["diagnostics/frac_to_right_mean"]   = frac_to_right.mean()
            diag["diagnostics/frac_to_right_median"] = frac_to_right.median()
            diag["diagnostics/frac_to_right_min"]    = frac_to_right.min()
            diag["diagnostics/frac_to_right_max"]    = frac_to_right.max()

            if syn_and_valid.any():
                dt_syn = delta_t[syn_and_valid]
                diag["diagnostics/delta_t_syn_mean"]       = dt_syn.mean()
                diag["diagnostics/delta_t_syn_median"]     = dt_syn.median()
                diag["diagnostics/delta_t_syn_min"]        = dt_syn.min()
                diag["diagnostics/delta_t_syn_max"]        = dt_syn.max()
                zero_mask = dt_syn == 0
                diag["diagnostics/delta_t_syn_zero_count"] = zero_mask.sum().float()
                diag["diagnostics/delta_t_syn_zero_frac"]  = zero_mask.float().mean()

                iid_src  = info.interval_id[:, :-1]
                iid_src2 = iid_src[:, :-1]
                iid_tgt2 = iid_src[:, 1:]
                inter_syn_mask = (
                    is_syn_src[:, :-1]
                    & is_syn_src[:, 1:]
                    & (iid_src2 == iid_tgt2)
                    & (iid_src2 >= 0)
                    & valid[:, :-1]
                )
                if inter_syn_mask.any():
                    dt_inter = delta_t[:, :-1][inter_syn_mask]
                    diag["diagnostics/dt_inter_syn_mean"]   = dt_inter.mean()
                    diag["diagnostics/dt_inter_syn_median"] = dt_inter.median()
                    diag["diagnostics/dt_inter_syn_min"]    = dt_inter.min()
                    diag["diagnostics/dt_inter_syn_max"]    = dt_inter.max()
                    diag["diagnostics/dt_inter_syn_count"]  = torch.tensor(float(dt_inter.numel()), device=device)
                else:
                    for k in ["diagnostics/dt_inter_syn_mean", "diagnostics/dt_inter_syn_median",
                              "diagnostics/dt_inter_syn_min",  "diagnostics/dt_inter_syn_max",
                              "diagnostics/dt_inter_syn_count"]:
                        diag[k] = torch.tensor(float("nan"), device=device)
            else:
                for k in [
                    "diagnostics/delta_t_syn_mean", "diagnostics/delta_t_syn_median",
                    "diagnostics/delta_t_syn_min",  "diagnostics/delta_t_syn_max",
                    "diagnostics/delta_t_syn_zero_count", "diagnostics/delta_t_syn_zero_frac",
                    "diagnostics/dt_inter_syn_mean", "diagnostics/dt_inter_syn_median",
                    "diagnostics/dt_inter_syn_min",  "diagnostics/dt_inter_syn_max",
                    "diagnostics/dt_inter_syn_count",
                ]:
                    diag[k] = torch.tensor(float("nan"), device=device)
        else:
            for k in [
                "diagnostics/rate_syn_mean", "diagnostics/rate_syn_max", "diagnostics/rate_syn_median",
                "diagnostics/delta_from_left_mean", "diagnostics/delta_from_left_median",
                "diagnostics/delta_from_left_min",
                "diagnostics/frac_to_right_mean", "diagnostics/frac_to_right_median",
                "diagnostics/frac_to_right_min", "diagnostics/frac_to_right_max",
                "diagnostics/delta_t_syn_mean", "diagnostics/delta_t_syn_median",
                "diagnostics/delta_t_syn_min",  "diagnostics/delta_t_syn_max",
                "diagnostics/delta_t_syn_zero_count", "diagnostics/delta_t_syn_zero_frac",
                "diagnostics/dt_inter_syn_mean", "diagnostics/dt_inter_syn_median",
                "diagnostics/dt_inter_syn_min",  "diagnostics/dt_inter_syn_max",
                "diagnostics/dt_inter_syn_count",
            ]:
                diag[k] = torch.tensor(float("nan"), device=device)

        tc = stats.total_clusters
        tt = stats.total_tokens
        ts = stats.total_synthetic_tokens
        diag["diagnostics/compressed_clusters_frac"] = torch.tensor(
            stats.compressed_clusters / tc if tc > 0 else 0.0, device=device)
        diag["diagnostics/compressed_tokens_frac"] = torch.tensor(
            stats.compressed_tokens / tt if tt > 0 else 0.0, device=device)
        diag["diagnostics/compressed_clusters"]    = torch.tensor(float(stats.compressed_clusters), device=device)
        diag["diagnostics/compressed_tokens"]      = torch.tensor(float(stats.compressed_tokens),   device=device)
        diag["diagnostics/total_clusters"]         = torch.tensor(float(tc), device=device)
        diag["diagnostics/total_tokens"]           = torch.tensor(float(tt), device=device)
        diag["diagnostics/displaced_tokens"]       = torch.tensor(float(stats.displaced_tokens), device=device)
        diag["diagnostics/displaced_tokens_frac"]  = torch.tensor(
            stats.displaced_tokens / ts if ts > 0 else 0.0, device=device)
        diag["diagnostics/mean_displacement"]      = torch.tensor(stats.mean_displacement,  device=device)
        diag["diagnostics/max_displacement"]       = torch.tensor(stats.max_displacement,   device=device)
        diag["diagnostics/mean_cluster_size"]      = torch.tensor(stats.mean_cluster_size,  device=device)
        diag["diagnostics/max_cluster_size"]       = torch.tensor(float(stats.max_cluster_size), device=device)
        diag["diagnostics/mean_cluster_R"]         = torch.tensor(stats.mean_cluster_R,     device=device)
        diag["diagnostics/max_cluster_R"]          = torch.tensor(stats.max_cluster_R,      device=device)

        pr  = stats.order_pairs_raw
        pf  = stats.order_pairs_final
        diag["diagnostics/order_clusters_checked"] = torch.tensor(
            float(stats.order_clusters), device=device)
        diag["diagnostics/order_pairs_raw"] = torch.tensor(float(pr), device=device)
        diag["diagnostics/order_correct_raw"] = torch.tensor(
            float(stats.order_correct_raw), device=device)
        diag["diagnostics/order_frac_correct_raw"] = torch.tensor(
            stats.order_correct_raw / pr if pr > 0 else float("nan"), device=device)
        diag["diagnostics/order_pairs_final"] = torch.tensor(float(pf), device=device)
        diag["diagnostics/order_correct_final"] = torch.tensor(
            float(stats.order_correct_final), device=device)
        diag["diagnostics/order_frac_correct_final"] = torch.tensor(
            stats.order_correct_final / pf if pf > 0 else float("nan"), device=device)

        if has_rates:
            N          = min(self.n_heatmap, idx.shape[0])
            rs2        = rates[:N, :-1, :]
            idx_s2     = idx_src[:N]
            tgt2       = targets[:N]
            tgt_age2   = targets_age[:N]
            age_s2     = age_src[:N]
            valid2     = valid[:N]
            is_syn2    = is_syn_src[:N]
            dt2        = delta_t[:N]

            total_rates = torch.logsumexp(rs2, dim=-1)
            total_rates[idx_s2 == 0] = float("nan")
            diag["heatmap/log_total_rates"] = total_rates.detach().cpu()

            tgt_rates = torch.gather(rs2, 2, tgt2.unsqueeze(-1)).squeeze(-1)
            tgt_rates[~valid2] = float("nan")
            diag["heatmap/log_target_rates"] = torch.log(tgt_rates.clamp(min=1e-12)).detach().cpu()

            dt_hm         = dt2.clone()
            dt_hm[~valid2] = float("nan")
            diag["heatmap/log_inter_event_times"] = torch.log(dt_hm.clamp(min=1e-12)).detach().cpu()

            dt_syn         = dt_hm.clone()
            dt_syn[~is_syn2] = float("nan")
            diag["heatmap/log_inter_event_times_synonly"] = torch.log(dt_syn.clamp(min=1e-12)).detach().cpu()

            syn_hm = is_syn2.float()
            syn_hm[idx_s2 == 0] = float("nan")
            diag["heatmap/synthetic_mask"] = syn_hm.detach().cpu()

            if stats.age_pre_clamp is not None:
                age_pc = stats.age_pre_clamp[:N, :-1].to(age.device)
                dt_pc  = tgt_age2 - age_pc
                dt_pc[~valid2] = float("nan")
                diag["heatmap/log_inter_event_times_pre_clamp_all"] = torch.log(
                    dt_pc.clamp(min=1e-12)).detach().cpu()
                dt_pc[~is_syn2] = float("nan")
                diag["heatmap/log_inter_event_times_pre_clamp_synonly"] = torch.log(
                    dt_pc.clamp(min=1e-12)).detach().cpu()

        return diag


@torch.no_grad()
def log_at_prev_dx(
    *,
    idx: torch.Tensor,              
    logits: torch.Tensor,           
    dx_token: int,
    whitelist: list[int] | None = None,
    pad_token: int = 0,
) -> torch.Tensor:
    
    B, L = idx.shape
    device = idx.device
    V = logits.shape[-1]

    is_pad = idx == pad_token
    is_dx  = idx == dx_token

    is_wl = torch.zeros_like(idx, dtype=torch.bool)
    if whitelist is not None and len(whitelist) > 0:
        wl_t = torch.tensor(whitelist, device=device, dtype=idx.dtype)
        is_wl = torch.isin(idx, wl_t)

    positions = torch.arange(L, device=device).unsqueeze(0).expand(B, L)

    prev_dx_pos = torch.where(is_dx, positions, torch.full_like(positions, -1))
    prev_dx_pos = torch.cummax(prev_dx_pos, dim=1)[0] 

    prev_dx_pos_clamped = prev_dx_pos.clamp(min=0)
    gather_idx = prev_dx_pos_clamped.unsqueeze(-1).expand(B, L, V)
    logits_prev_dx = torch.gather(logits, 1, gather_idx)

    normal_token = (~is_pad) & (~is_dx) & (~is_wl)
    has_prev_dx  = prev_dx_pos >= 0
    use_prev_dx  = normal_token & has_prev_dx

    out = logits.clone()
    out = torch.where(use_prev_dx.unsqueeze(-1), logits_prev_dx, out)
    return out