import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy

from delphi.model.tpp import HawkesHead, NeuralTPPHead, nll_hawkes
from delphi.model.utils import (
    causal_attention_mask,
    exponential_nll,
    incremental_attention_mask,
    nll_homogeneous_cluster_poisson,
    nll_homogeneous_poisson,
    sample_competing_exponentials,
    sample_homo_cluster_poisson,
    self_terminate_single,
    untie,
)


class AgeEncoding(nn.Module):

    def __init__(
        self, n_embd: int, norm_factor: float = 365.25, max_wavelen: float = 10000.0
    ):
        super().__init__()
        div_term = torch.exp(
            torch.arange(0, n_embd, 2) * (-math.log(max_wavelen) / n_embd)
        )
        self.register_buffer("div_term", div_term)
        self.n_embd = n_embd
        self.linear = torch.nn.Linear(n_embd, n_embd, bias=False)

        self.norm_factor = norm_factor
    
    def forward(self, x: torch.Tensor):
        """
        Arguments:
            x: Tensor, shape ``[seq_len, batch_size, embedding_dim]``
        """
        time_years = x / self.norm_factor
        y = torch.zeros(
            x.shape[0], x.shape[1], self.n_embd, device=x.device, dtype=x.dtype
        )
        y[..., 0::2] = torch.sin(time_years * self.div_term)  # * (1-self.div_term)
        y[..., 1::2] = torch.cos(time_years * self.div_term)  # * (1-self.div_term)
        y = self.linear(y)

        return y


class LayerNorm(nn.Module):
    """LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False"""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def forward(self, x, attn_mask, past_kv=None):
        B, T, C = x.size()
        # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(
            1, 2
        )  # (B, nh, T, hs)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)  # (B, nh, T_total, hs)
            v = torch.cat([past_kv[1], v], dim=2)  # (B, nh, T_total, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T_total) -> (B, nh, T, T_total)
        # manual implementation of attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(attn_mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, T_total) x (B, nh, T_total, hs) -> (B, nh, T, hs)
        y = (
            y.transpose(1, 2).contiguous().view(B, T, C)
        )  # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y, att, (k, v)


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, attn_mask, past_kv=None):
        y, att, new_kv = self.attn(self.ln_1(x), attn_mask, past_kv=past_kv)
        x = x + y
        x = x + self.mlp(self.ln_2(x))
        return x, att, new_kv


@dataclass
class Delphi2MConfig:
    # defaults to config of the OG delphi-2m ckpt
    block_size: None | int = 48
    vocab_size: int = 1270
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 120
    dropout: float = 0.1
    token_dropout: float = 0.0
    t_min: float = 0.1
    bias: bool = False
    mask_ties: bool = True
    attn_mask: str = "time"
    weight_tying: bool = True
    ignore_tokens: None | list = field(
        default_factory=lambda: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    )  # 0 always ignored
    #NO_EVENT_TOKEN = 1
    #SEX = ["female", "male"]
    whitelist: None | list = None
    no_event_rate: None | float = None
    mask_no_event_attention: bool = False
    loss: str = "default"  # homo_poisson, homo_cluster_poisson
    time_unit: float = 1.0
    aux_head: str = "linear"
    ce_beta: float = 1.0
    dt_beta: float = 1.0
    self_terminate: bool = True
    self_terminate_except: None | list = field(default_factory=lambda: [1])
    n_integrate_grid: int = 20  # number of grid points for neural_tpp compensator

    # Interval attention settings
    dx_token: None | int = None
    """
    Token id of the dx_token sentinel inserted by dissolve_clusters.
    Must be set before using interval_attention (e.g. from UKBDataset.dx_token).
    None disables the feature gracefully.
    """

    def __post_init__(self):
        if "cluster" in self.loss:
            assert not self.mask_ties


class Delphi2M(nn.Module):

    model_type = "delphi-2m"

    def __init__(self, config: Delphi2MConfig):
        super().__init__()
        self.config = config

        self._last_compression_stats = {
            "compressed_clusters": 0,
            "total_clusters": 0,
            "compressed_tokens": 0,
            "total_tokens": 0,
            
        }

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wae=AgeEncoding(n_embd=config.n_embd),
                token_drop=nn.Dropout(config.token_dropout),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )

        if config.loss in {"default", "homo_poisson", "homo_cluster_poisson"}:
            self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
            if self.config.weight_tying:
                self.transformer.wte.weight = self.lm_head.weight

        if config.loss == "hawkes":
            self.param_head = HawkesHead(
                n_embd=config.n_embd, vocab_size=config.vocab_size
            )

        if config.loss == "neural_tpp":
            self.neural_tpp_head = NeuralTPPHead(
                n_embd=config.n_embd,
                vocab_size=config.vocab_size,
                time_encoder=AgeEncoding(n_embd=config.n_embd),
                n_integrate_grid=config.n_integrate_grid,
                self_terminate=config.self_terminate,
                self_terminate_except=config.self_terminate_except,
                time_unit=config.time_unit,
            )

        if "cluster" in config.loss:
            if self.config.aux_head == "linear":
                self.aux_head = nn.Linear(config.n_embd, 1, bias=True)
            elif self.config.aux_head == "mlp":
                self.aux_head = nn.Sequential(
                    nn.Linear(config.n_embd, 32), nn.GELU(), nn.Linear(32, 1)
                )
            else:
                raise ValueError

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )
        
            
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def targets(self):
        all = torch.arange(self.config.vocab_size)
        targets = all[~torch.isin(all, torch.tensor(self.config.ignore_tokens))]
        return targets

    def loss(
        self,
        outputs: dict[str, torch.Tensor],
        idx: torch.Tensor,
        targets: torch.Tensor,
        age: torch.Tensor,
        targets_age: torch.Tensor,
    ):
        terminate_except = torch.tensor(
            self.config.self_terminate_except, device=idx.device
        )

        if self.config.mask_ties:
            outputs, age = untie(outputs, age, targets_age)

        # neural_tpp receives raw days and normalizes internally
        if self.config.loss != "neural_tpp":
            targets_age = targets_age / self.config.time_unit
            age = age / self.config.time_unit

        if self.config.loss == "default":
            logits = outputs["logits"]
            loss_ce = F.cross_entropy(
                # (b, l, n_vocab) -> (b, n_vocab, l)
                logits.permute(0, 2, 1),
                targets,
                reduction="none",
            )
            dt = targets_age - age
            dt = torch.clamp(dt, min=self.config.t_min)
            loss_dt = exponential_nll(
                delta_t=dt,
                log_lambda=torch.logsumexp(logits, -1),
                t_min=self.config.t_min,
            )

            return {"loss_ce": loss_ce, "loss_dt": loss_dt}
        elif self.config.loss == "homo_poisson":
            nll = nll_homogeneous_poisson(
                log_intensity=outputs["logits"],
                targets=targets,
                idx=idx,
                targets_age=targets_age,
                age=age,
                terminate=self.config.self_terminate,
                terminate_except=terminate_except,
            )

            return {"loss_nll": nll}
        elif self.config.loss == "homo_cluster_poisson":
            logits, thresh_logits = outputs["logits"], outputs["aux_rates"]
            nll, nll_cluster, cooccur = nll_homogeneous_cluster_poisson(
                log_intensity=logits,
                log_aux_intensity=thresh_logits,
                targets=targets,
                targets_age=targets_age,
                age=age,
            )
            return {"loss_nll": nll, "loss_cluster": nll_cluster, "mask": ~cooccur}
        elif self.config.loss == "hawkes":
            nll = nll_hawkes(
                mu=outputs["mu"],
                alpha=outputs["alpha"],
                beta=outputs["beta"],
                age=age,
                idx=idx,
                targets_age=targets_age,
                targets=targets,
            )
            return {"loss_nll": nll}
        elif self.config.loss == "neural_tpp":
            nll = self.neural_tpp_head.nll(
                h=outputs["h"],
                targets=targets,
                age=age,
                targets_age=targets_age,
                idx=idx,
            )
            return {"loss_nll": nll}
        else:
            raise NotImplementedError

    def forward(
            self, idx, age, targets=None, targets_age=None, past_kvs=None, past_pad=None
        ):
            tok_emb = self.transformer.wte(idx)
            age_emb = self.transformer.wae(age.unsqueeze(-1))
            x = self.transformer.token_drop(tok_emb) * (1 - self.config.token_dropout)
            x = x + age_emb
            x = self.transformer.drop(x)
            pad = idx > 0
            if self.config.mask_no_event_attention:
                pad = idx > 1
            if past_kvs is not None:
                attn_mask = incremental_attention_mask(new_pad=pad, past_pad=past_pad)
            elif self.config.attn_mask == "triangular":
                attn_mask = causal_attention_mask(pad=pad)
            else:
                attn_mask = causal_attention_mask(pad=pad, timestep=age)
            # NOTE: No interval-aware mask augmentation needed.
            # After prepare_batch reassigns synthetic times and re-sorts,
            # the standard time-based causal mask (k_time <= q_time) already
            # produces the correct pattern:
            #   - Each dissolved token sees all *earlier* dissolved tokens 
            #     in the same cluster (awareness of previous ones)
            #   - No dissolved token sees *later* ones (strict causality)
            #   - The dx_token sees all dissolved tokens (it has the latest time)
            att = []
            new_kvs = []
            for i, block in enumerate(self.transformer.h):
                past_kv = past_kvs[i] if past_kvs is not None else None
                x, a, new_kv = block(x, attn_mask, past_kv=past_kv)
                att.append(a)
                new_kvs.append(new_kv)
            x = self.transformer.ln_f(x)
            att = torch.stack(att)
            misc = dict()
            misc["attn_mask"] = attn_mask
            misc["attn"] = att
            misc["past_kvs"] = new_kvs
            misc["cur_pad"] = pad
            outputs = dict()
            if hasattr(self, "lm_head"):
                logits = self.lm_head(x)
                if self.config.no_event_rate is not None:
                    logits[..., 1] = math.log(self.config.no_event_rate)
                outputs["logits"] = logits
            if hasattr(self, "aux_head"):
                aux_rates = self.aux_head(x)
                outputs["aux_rates"] = aux_rates.squeeze(-1)
            if hasattr(self, "param_head"):
                params = self.param_head(x)
                outputs.update(params)
            if hasattr(self, "neural_tpp_head"):
                outputs["h"] = x
            if (targets is not None) and (targets_age is not None):
                ignored_tokens = [0]
                if self.config.ignore_tokens is not None:
                    ignored_tokens += self.config.ignore_tokens.copy()
                is_valid_target = targets != 0
                for k in ignored_tokens:
                    is_valid_target *= targets != k
                loss = self.loss(
                    outputs=outputs,
                    idx=idx,
                    targets=targets,
                    age=age,
                    targets_age=targets_age,
                )
                loss_mask = is_valid_target
                if "mask" in loss:
                    loss_mask *= loss["mask"]
                    del loss["mask"]
                for loss_key in loss.keys():
                    loss[loss_key] = torch.mean(loss[loss_key][loss_mask])
            else:
                loss = None
            return outputs, loss, misc
    @torch.no_grad()
    def sample_next(self, outputs: dict[str, torch.Tensor], idx: torch.Tensor):
        if self.config.loss in {"default", "homo_poisson"}:
            logits = outputs["logits"][:, -1, :]
            logits = self_terminate_single(
                idx=idx,
                logits=logits,
                terminate_except=torch.tensor(self.config.self_terminate_except).to(
                    idx.device
                ),
            )
            idx_next, time_til_next = sample_competing_exponentials(logits=logits)
        elif self.config.loss == "homo_cluster_poisson":
            logits = outputs["logits"][:, -1, :]
            logits = self_terminate_single(
                idx=idx,
                logits=logits,
                terminate_except=torch.tensor(self.config.self_terminate_except).to(
                    idx.device
                ),
            )
            idx_next, time_til_next = sample_homo_cluster_poisson(
                logits=logits, thresh_logits=outputs["aux_rates"][:, -1]
            )
        else:
            raise NotImplementedError
        return idx_next, time_til_next
    
    # ------------------------------------------------------------------
    # Interval-aware time reassignment methods
    # ------------------------------------------------------------------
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
    def compute_interval_rates(self, idx: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
        """
        Lightweight no-gradient forward pass to obtain the model's
        per-event-type intensities at every sequence position.
        Args:
            idx: (B, L) token indices
            age: (B, L) token ages in days
        Returns:
            log_rates: (B, L, V) log-intensities (logits) at each position
        """
        was_training = self.training
        self.eval()
        try:
            tok_emb = self.transformer.wte(idx)
            age_emb = self.transformer.wae(age.unsqueeze(-1))
            x = tok_emb + age_emb
            x = self.transformer.drop(x)
            pad = idx > 0
            if self.config.mask_no_event_attention:
                pad = idx > 1
            if self.config.attn_mask == "triangular":
                attn_mask = causal_attention_mask(pad=pad)
            else:
                attn_mask = causal_attention_mask(pad=pad, timestep=age)
            for block in self.transformer.h:
                x, _, _ = block(x, attn_mask)
            x = self.transformer.ln_f(x)
            if not hasattr(self, "lm_head"):
                raise NotImplementedError(
                    "compute_interval_rates requires lm_head (loss in "
                    "{'default', 'homo_poisson', 'homo_cluster_poisson'})"
                )
            logits = self.lm_head(x)  # (B, L, V)
            return logits
        finally:
            if was_training:
                self.train()
    
    @torch.no_grad()
    def reassign_synthetic_times(
        self,
        idx: torch.Tensor,
        age: torch.Tensor,
        mode: str | None = None,
        generator: torch.Generator | None = None,
        t_min_inter: float = 0.01,
    ) -> torch.Tensor:
        if mode is None:
            mode = "deterministic"
        dx_token = self.config.dx_token
        if dx_token is None:
            raise RuntimeError(
                "reassign_synthetic_times called but config.dx_token is None."
            )
        info = self.identify_intervals(
            idx, age, dx_token, whitelist = self.config.whitelist
        )
        is_syn = info["is_synthetic"]
        if not is_syn.any():
            self._last_compression_stats = {
                "compressed_clusters": 0,
                "total_clusters": 0,
                "compressed_tokens": 0,
                "total_tokens": 0,
            }
            return age
    
        logits = self.compute_interval_rates(idx, age)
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
                #until here could be deleted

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
        self._last_compression_stats = {
            "compressed_clusters": total_compressed_clusters,
            "total_clusters": total_clusters,
            "compressed_tokens": total_compressed_tokens,
            "total_tokens": total_syn_tokens,
            "displaced_tokens": total_displaced_tokens,
            "total_synthetic_tokens": total_syn_tokens,
            "mean_displacement": mean_displacement,
            "max_displacement": max_displacement,
            "mean_cluster_size": mean_cluster_size,
            "mean_cluster_R": mean_cluster_R,
            "max_cluster_size": max_cluster_size,
            "max_cluster_R": max_cluster_R,
            "age_pre_clamp": age_pre_clamp,
        }
        return age_new

    @torch.no_grad()
    def prepare_batch(
        self,
        idx: torch.Tensor,
        age: torch.Tensor,
        mode: str | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Called before each training/eval forward pass.
        Reassigns synthetic times and re-sorts by time.
        """
        
        if self.config.dx_token is None:
            return idx, age
            
        age = self.reassign_synthetic_times(
            idx, age, mode=mode, generator=generator
        )

        sort_idx = torch.argsort(age, dim=1, stable=True)
        idx = torch.gather(idx, 1, sort_idx)
        age = torch.gather(age, 1, sort_idx)

        return idx, age

@torch.no_grad()
def generate(
    model: torch.nn.Module,
    idx: torch.Tensor,
    age: torch.Tensor,
    termination_tokens: list | torch.Tensor,
    max_new_tokens: None | int | float = None,
    max_age: float | torch.Tensor = 85 * 365.25,
    stop_at_block_size: bool = True,
    exclude_pad: bool = True,
    cached: bool = True,
):

    termination_tokens = torch.tensor(
        termination_tokens, dtype=torch.int64, device=idx.device
    )

    if max_new_tokens is None:
        max_new_tokens = float("inf")

    if isinstance(max_age, torch.Tensor):
        assert len(max_age.shape) == 1
        assert max_age.shape[0] == age.shape[0]
    else:
        max_age = torch.full((age.shape[0],), fill_value=max_age).to(idx.device)  # type: ignore
    max_age = max_age.unsqueeze(1)  # type: ignore

    batch_size = idx.shape[0]
    active_indices = torch.arange(batch_size, device=idx.device)
    completed_idx, completed_age = dict(), dict()
    cur_idx = idx.clone()
    cur_age = age.clone()

    ignore_tokens = [0]
    if (
        hasattr(model.config, "ignore_tokens")
        and model.config.ignore_tokens is not None
    ):
        ignore_tokens += model.config.ignore_tokens

    pmt_cnt = (idx > 0).sum(dim=1)
    gen_cnt = torch.zeros_like(pmt_cnt)

    cache_kvs = None  # list of (k, v) per layer; None triggers full pass
    cache_pad = None  # (B_active, T_cached) bool

    while len(active_indices) > 0:
        if not cached or cache_kvs is None:
            outputs, _, misc = model(cur_idx, cur_age)
        else:
            T_cached = cache_kvs[0][0].shape[2]
            new_idx = cur_idx[:, T_cached:]
            new_age = cur_age[:, T_cached:]
            outputs, _, misc = model(
                new_idx, new_age, past_kvs=cache_kvs, past_pad=cache_pad
            )
            cache_pad = torch.cat([cache_pad, misc["cur_pad"]], dim=1)

        if cached:
            cache_kvs = misc["past_kvs"]
            if cache_pad is None:
                cache_pad = misc["cur_pad"]

        idx_next, time_til_next = model.sample_next(outputs=outputs, idx=cur_idx)
        age_next = cur_age[..., [-1]] + time_til_next
        age_next[time_til_next == -1e4] = -1e4

        gen_cnt[active_indices] += (idx_next > 0).sum(dim=1)
        cur_idx = torch.cat((cur_idx, idx_next), dim=1)
        cur_age = torch.cat((cur_age, age_next), dim=1)

        terminated = torch.isin(idx_next, termination_tokens).any(-1)
        aged_out = (age_next > max_age[active_indices]).any(-1)
        if stop_at_block_size and (model.config.block_size is not None):
            # cur_idx includes the newly added token
            if exclude_pad:
                block_size = (cur_idx != 0).sum(dim=1)
            else:
                block_size = torch.full_like(
                    active_indices, fill_value=cur_idx.shape[1]
                )
            reached_block = block_size >= model.config.block_size
        else:
            reached_block = torch.zeros_like(terminated)
        maxed_out = gen_cnt[active_indices] >= max_new_tokens
        should_stop = terminated | aged_out | reached_block | maxed_out

        if should_stop.any():
            # identify indices relative to the current active batch
            stop_indices = torch.where(should_stop)[0]
            for local_i in stop_indices:
                global_i = active_indices[local_i].item()
                completed_idx[global_i] = cur_idx[local_i]
                completed_age[global_i] = cur_age[local_i]
            # filter the running batch to keep only unfinished sequences
            cur_idx = cur_idx[~should_stop]
            cur_age = cur_age[~should_stop]
            active_indices = active_indices[~should_stop]
            if cached and cache_kvs is not None:
                cache_kvs = [(k[~should_stop], v[~should_stop]) for k, v in cache_kvs]
                cache_pad = cache_pad[~should_stop]

        if len(active_indices) == 0:
            break

    max_len = max(t.numel() for t in completed_idx.values())
    final_idx = torch.full((batch_size, max_len), 0, dtype=idx.dtype, device=idx.device)
    final_age = torch.full(
        (batch_size, max_len), -1e4, dtype=age.dtype, device=age.device
    )
    for i in range(batch_size):
        idx_i, age_i = completed_idx[i], completed_age[i]
        final_idx[i, -idx_i.numel() :] = idx_i
        final_age[i, -age_i.numel() :] = age_i

    final_idx[final_age > max_age] = 1
    final_age = torch.clamp(final_age, max=max_age)

    sort_by_age = torch.argsort(final_age, dim=1)
    age = torch.take_along_dim(input=final_age, indices=sort_by_age, dim=1)
    idx = torch.take_along_dim(input=final_idx, indices=sort_by_age, dim=1)

    margin = torch.min(torch.sum(idx == 0, dim=1)).item()
    idx, age = idx[:, margin:], age[:, margin:]

    return (
        idx,
        age,
        {
            "n_prompt": pmt_cnt.detach().cpu().numpy(),
            "n_gen": gen_cnt.detach().cpu().numpy(),
        },
    )
