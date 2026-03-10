import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.nn import functional as F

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
        ignore_tokens: list[int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Vectorized identification of dissolved tokens and their interval
        boundaries.  Called once per batch before time reassignment.
        A dissolved (synthetic) token is any token that:
        - is not padding (0)
        - is not the dx_token itself
        - is not in ignore_tokens (sex, lifestyle, no_event, etc.)
        Its interval is bounded by:
        - LEFT:  the most recent non-synthetic token to its left
                    (could be dx_token, no_event, sex, lifestyle, etc.)
        - RIGHT: the next dx_token to its right
        Args:
            idx:           (B, L) token indices
            age:           (B, L) token ages in days
            dx_token:      integer id of the dx_token
            ignore_tokens: list of token ids to exclude from synthetic set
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
        is_ignored = torch.zeros_like(idx, dtype=torch.bool)
        if ignore_tokens is not None:
            ignore_t = torch.tensor(ignore_tokens, device=device, dtype=idx.dtype)
            is_ignored = torch.isin(idx, ignore_t)
        # Non-synthetic = padding OR dx_token OR ignored (whitelist)
        is_non_synthetic = is_pad | is_dx | is_ignored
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
    ) -> torch.Tensor:
        """
        Vectorized replacement of synthetic times using right-truncated
        exponentials parameterised by each token's own event-type rate
        from the model's predictions at the left boundary.
        Args:
            idx:  (B, L) token indices
            age:  (B, L) ages in days
            mode: "sampling" or "deterministic"; defaults to "deterministic"
            generator: optional torch.Generator for reproducibility
        Returns:
            age_new: (B, L) with reassigned synthetic times
        """
        if mode is None:
            mode = "deterministic"
        dx_token = self.config.dx_token
        if dx_token is None:
            raise RuntimeError(
                "reassign_synthetic_times called but config.dx_token is None."
            )
        info = self.identify_intervals(
            idx, age, dx_token, ignore_tokens=self.config.ignore_tokens
        )
        is_syn = info["is_synthetic"]  # (B, L)
        if not is_syn.any():
            return age
        # ── Get per-type logits from lightweight forward pass ──
        logits = self.compute_interval_rates(idx, age)  # (B, L, V)
        # ── Gather parameters for all synthetic positions ──
        t_left = info["t_left"]       # (B, L)
        t_right = info["t_right"]     # (B, L)
        rate_src = info["rate_src"]   # (B, L)
        # Gather the full logit vector at each rate source position: (B, L, V)
        V = logits.shape[-1]
        rate_src_expanded = rate_src.unsqueeze(-1).expand(-1, -1, V)  # (B, L, V)
        src_logits = torch.gather(logits, 1, rate_src_expanded)       # (B, L, V)
        # For each synthetic token, look up the rate for its specific event type
        token_ids = idx.clone()  # (B, L)
        token_ids_expanded = token_ids.unsqueeze(-1)  # (B, L, 1)
        per_token_logits = torch.gather(src_logits, 2, token_ids_expanded).squeeze(-1)  # (B, L)
        # Extract only the synthetic positions
        lam_syn = torch.exp(per_token_logits[is_syn])  # (N_syn,)
        R_syn = (t_right - t_left)[is_syn]              # (N_syn,)
        tl_syn = t_left[is_syn]                         # (N_syn,)
        
        
        # In reassign_synthetic_times, replace fixed EPS:
        EPS_FRAC = 0.01  # 1% of interval
        EPS_MIN = 0.1    # minimum 0.1 days — survives float32 at age ~50000
        EPS = torch.clamp(R_syn * EPS_FRAC, min=EPS_MIN)

        lam_safe = lam_syn.clamp(min=1e-12)
        a = EPS
        b = (R_syn - EPS).clamp(min=2 * EPS)
        
        if mode == "sampling":
            # CDF at interval boundaries
            F_a = -torch.expm1(-lam_safe * a)  # 1 - exp(-λa)
            F_b = -torch.expm1(-lam_safe * b)  # 1 - exp(-λb)
        
            u = torch.rand(
                lam_syn.shape,
                dtype=lam_syn.dtype,
                device=lam_syn.device,
                generator=generator,
            )
            
        
            # inverse CDF mapping u ∈ (0,1) → (a, b) exactly
            inner = torch.clamp(1.0 - (F_a + u * (F_b - F_a)), min=1e-12)
            delta = -(1.0 / lam_safe) * torch.log(inner)
            
            # instead of clamping all tokens to the same boundary value lam_max
            # when delta collapses due to extreme rates, randomise within (0.001, EPS)
            degenerate = delta < EPS
            if degenerate.any():
                print("degenerate: ", delta, " < EPS: ", EPS)
                u_fallback = torch.rand(
                    degenerate.sum(),
                    dtype=lam_syn.dtype,
                    device=lam_syn.device,
                    generator=generator,
                )
                delta[degenerate] = 0.001 + u_fallback * (EPS[degenerate] - 0.001)

        
        else:  # deterministic
            # E[X | a < X < b] for TruncExp
            exp_a = torch.exp(-lam_safe * a)
            exp_b = torch.exp(-lam_safe * b)
            denom = (exp_a - exp_b).clamp(min=1e-12)
            delta = (a * exp_a - b * exp_b) / denom + 1.0 / lam_safe
        
            # Taylor fallback for very small λ(b-a): E → (a+b)/2
            small = (lam_safe * (b - a)) < 1e-4
            delta = torch.where(small, (a + b) * 0.5, delta)

            degenerate       = delta < EPS
            delta = torch.where(degenerate, (0.001 + EPS) * 0.5, delta)
        
        new_times = tl_syn + delta
    
        
        # Each synthetic token gets its own sampled/expected time scattered
        # back to its own position. No detachment between tokens and times.
        # The global argsort in prepare_batch then physically relocates tokens
        # to new sequence positions ordered by these times.
        b_idx = torch.where(is_syn)[0]   # (N_syn,) batch indices
        s_idx = torch.where(is_syn)[1]   # (N_syn,) sequence indices

        age_new = age.clone()
        age_new[b_idx, s_idx] = new_times.to(age.dtype)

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
            
        age = self.reassign_synthetic_times(idx, age, mode=mode, generator=generator)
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
