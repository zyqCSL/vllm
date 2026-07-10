# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only YOCO (You Only Cache Once) model for vLLM.

YOCO is a decoder-decoder MoE model.  The first ``n_self_layers`` layers form a
sliding-window *self-decoder* whose weights are shared across ``universal_loop``
passes (each pass gets its own KV cache).  A single global cross-KV is then
produced once from ``yoco_norm(h)`` and every *cross-decoder* layer reads that
one shared cache.  All layers use differential attention and a shared-expert
MoE.

This implementation is re-derived from the training reference
(``llm-train/llm/arch/model.py`` and siblings) and matched 1:1 against the
single-GPU eager PyTorch reference used for accuracy validation:

  * fp32 residual stream; every sub-layer runs in bf16 (RMSNorm casts its input
    to bf16, eps = ``rms_norm_eps``).
  * Differential attention: ``q_proj`` outputs ``2 * heads`` q-heads; after
    attention the even/odd output heads are combined as
    ``attn1 - sigmoid(lambda_proj(x)) * attn2`` (done in bf16, like the
    reference).
  * Self layers: affine qk-RMSNorm(head_dim) applied BEFORE neox RoPE
    (theta=rope_theta), sliding-window causal (window = ``yoco_window_size``).
  * Cross layers: NoPE, no qk-norm, global causal; K/V from the single boundary
    producer.
  * MoE (all layers): fp32 softmax router -> top-k -> renormalize routed experts
    (fused ``w13 = [gate || up]``, ``silu(gate) * up``) plus a shared expert
    scaled by ``sigmoid(shared_gate(x))``.

Sparse / Indexer attention is inactive for this checkpoint and is intentionally
omitted.  Fast-prefill (KV-sharing prefill split) is not implemented; the base
correctness path does not depend on it.
"""
from collections.abc import Iterable

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import (
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors

logger = init_logger(__name__)


def _diff_combine(
    attn_out: torch.Tensor, lam: torch.Tensor, num_eff_heads: int, head_dim: int
) -> torch.Tensor:
    """Differential-attention head combination (matches the reference, bf16).

    ``attn_out`` is ``(T, 2 * num_eff_heads * head_dim)`` flat.  The even output
    heads form ``attn1`` and the odd ones ``attn2``; the result is
    ``attn1 - sigmoid(lam) * attn2`` reshaped back to ``(T, num_eff_heads *
    head_dim)``.
    """
    t = attn_out.shape[0]
    heads = attn_out.view(t, 2 * num_eff_heads, head_dim)
    attn1 = heads[:, 0::2]
    attn2 = heads[:, 1::2]
    combined = attn1 - torch.sigmoid(lam).unsqueeze(-1) * attn2
    return combined.reshape(t, num_eff_heads * head_dim)


class YOCOSelfAttention(nn.Module):
    """Sliding-window differential self-attention (weights shared across the
    universal-loop passes)."""

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        self.head_dim = config.head_dim
        self.total_q_heads = 2 * config.head  # differential doubling
        self.total_kv_heads = config.kv_head
        self.num_q_heads = self.total_q_heads // tp
        self.num_kv_heads = max(1, self.total_kv_heads // tp)
        self.num_eff_heads = config.head // tp
        self.q_size = self.num_q_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_q_heads,
            self.total_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            config.head * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.lambda_proj = ColumnParallelLinear(
            config.hidden_size,
            config.head,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.lambda_proj",
        )
        # Affine per-head RMSNorm over head_dim, applied before RoPE.
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=True,
            rope_parameters={"rope_theta": config.rope_theta, "rope_type": "default"},
        )

    def forward(
        self, positions: torch.Tensor, x: torch.Tensor, attn: Attention
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # per-head affine qk-norm BEFORE rope
        q = self.q_norm(q.reshape(-1, self.head_dim)).reshape(-1, self.q_size)
        k = self.k_norm(k.reshape(-1, self.head_dim)).reshape(-1, self.kv_size)
        q, k = self.rotary_emb(positions, q, k)
        attn_out = attn(q, k, v)
        lam, _ = self.lambda_proj(x)
        out = _diff_combine(attn_out, lam, self.num_eff_heads, self.head_dim)
        out, _ = self.o_proj(out)
        return out


class YOCOCrossAttention(nn.Module):
    """Global NoPE differential cross-attention (q-only; K/V from the shared
    boundary producer)."""

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp = get_tensor_model_parallel_world_size()
        self.head_dim = config.cross_head_dim
        self.total_q_heads = 2 * config.cross_head
        self.num_q_heads = self.total_q_heads // tp
        self.num_eff_heads = config.cross_head // tp
        self.q_size = self.num_q_heads * self.head_dim

        self.q_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_q_heads * self.head_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_proj",
        )
        self.o_proj = RowParallelLinear(
            config.cross_head * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.lambda_proj = ColumnParallelLinear(
            config.hidden_size,
            config.cross_head,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.lambda_proj",
        )

    def forward(
        self,
        x: torch.Tensor,
        attn: Attention,
        yk: torch.Tensor,
        yv: torch.Tensor,
    ) -> torch.Tensor:
        q, _ = self.q_proj(x)
        # For the producer layer ``attn`` writes yk/yv into the shared cross
        # cache and attends against it; for the consumers yk/yv are ignored and
        # the shared cache is read via kv_sharing_target_layer_name.
        attn_out = attn(q, yk, yv)
        lam, _ = self.lambda_proj(x)
        out = _diff_combine(attn_out, lam, self.num_eff_heads, self.head_dim)
        out, _ = self.o_proj(out)
        return out


class YOCOSharedExpert(nn.Module):
    """SwiGLU FeedForwardNetwork used as the always-on shared expert."""

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.d_shared_expert] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            config.d_shared_expert,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        h = self.act_fn(gate_up)
        out, _ = self.down_proj(h)
        return out


class YOCOMoE(nn.Module):
    """Shared-expert MoE (all layers).  Routed experts via ``FusedMoE`` with an
    fp32 softmax router; the sigmoid-gated shared expert is added outside so the
    fp32 accumulation order matches the reference.  ``FusedMoE`` and the shared
    ``RowParallelLinear`` each perform their own TP/EP all-reduce, so the fp32
    sum below is over already-reduced full tensors."""

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        # Router logits are computed in fp32 (gate weight stored fp32).
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.moe_expert_num,
            bias=False,
            params_dtype=torch.float32,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.experts = FusedMoE(
            num_experts=config.moe_expert_num,
            top_k=config.moe_top_k,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_ffn_dim,
            renormalize=True,
            scoring_func="softmax",
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
        )
        self.shared_experts = YOCOSharedExpert(
            config, quant_config=quant_config, prefix=f"{prefix}.shared_experts"
        )
        self.shared_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.shared_gate",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden = x.shape
        x = x.view(-1, hidden)
        router_logits, _ = self.gate(x.float())
        routed = self.experts(hidden_states=x, router_logits=router_logits)

        shared = self.shared_experts(x)
        gate_score, _ = self.shared_gate(x)
        shared = shared * torch.sigmoid(gate_score)

        out = routed.float() + shared.float()
        return out.view(num_tokens, hidden)


class YOCODecoderLayer(nn.Module):
    """Weight-owning decoder layer (self or cross).  The KV-cache-owning
    ``Attention`` ops are supplied at call time so self weights can be shared
    across the universal-loop passes."""

    def __init__(
        self,
        config,
        is_cross: bool,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.is_cross = is_cross
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        if is_cross:
            self.self_attn = YOCOCrossAttention(
                config, quant_config=quant_config, prefix=f"{prefix}.self_attn"
            )
        else:
            self.self_attn = YOCOSelfAttention(
                config, quant_config=quant_config, prefix=f"{prefix}.self_attn"
            )
        self.mlp = YOCOMoE(config, quant_config=quant_config, prefix=f"{prefix}.mlp")

    def forward(
        self,
        positions: torch.Tensor,
        h: torch.Tensor,
        attn: Attention,
        yk: torch.Tensor | None = None,
        yv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.input_layernorm(h.to(torch.bfloat16))
        if self.is_cross:
            attn_out = self.self_attn(x, attn, yk, yv)
        else:
            attn_out = self.self_attn(positions, x, attn)
        h = h + attn_out.float()
        x = self.post_attention_layernorm(h.to(torch.bfloat16))
        h = h + self.mlp(x)
        return h


@support_torch_compile
class YOCOModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config

        self.n_layers = config.n_layers
        self.n_cross_layers = config.yoco_cross_layers
        self.n_self_layers = self.n_layers - self.n_cross_layers
        self.universal_loop = config.universal_loop

        tp = get_tensor_model_parallel_world_size()
        head_dim = config.head_dim
        cross_head_dim = config.cross_head_dim
        self_scale = head_dim**-0.5
        cross_scale = cross_head_dim**-0.5
        # vLLM converts sliding_window=N to flash window (N-1, 0); the training
        # kernel uses an inclusive window (yoco_window_size, 0).
        self.self_sliding_window = config.yoco_window_size + 1

        self_q_heads = (2 * config.head) // tp
        self_kv_heads = max(1, config.kv_head // tp)
        cross_q_heads = (2 * config.cross_head) // tp
        cross_kv_heads = max(1, config.cross_kv_head // tp)

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )

        # Weight-owning layers (self weights are shared across the loop passes).
        self.layers = nn.ModuleList(
            [
                YOCODecoderLayer(
                    config,
                    is_cross=(i >= self.n_self_layers),
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{i}",
                )
                for i in range(self.n_layers)
            ]
        )

        # Boundary cross-KV producer (NoPE).
        self.yoco_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.k_proj = ColumnParallelLinear(
            config.hidden_size,
            config.cross_kv_head * cross_head_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.k_proj",
        )
        self.v_proj = ColumnParallelLinear(
            config.hidden_size,
            config.cross_kv_head * cross_head_dim,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.v_proj",
        )

        # KV-cache-owning attention ops.  One flat list with globally-unique
        # single-integer prefixes (required by extract_layer_index / kv-cache
        # binding).  Indices [0, num_self_runners) are the self caches; index
        # num_self_runners is the cross-KV producer; the remaining cross layers
        # share the producer's cache.  The producer is constructed before the
        # consumers so kv-sharing validation sees it.
        self.num_self_runners = self.n_self_layers * self.universal_loop
        producer_idx = self.num_self_runners
        self.producer_target = f"{prefix}.attn_ops.{producer_idx}"
        attn_ops: list[Attention] = []
        for n in range(self.num_self_runners):
            attn_ops.append(
                Attention(
                    self_q_heads,
                    head_dim,
                    self_scale,
                    num_kv_heads=self_kv_heads,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    per_layer_sliding_window=self.self_sliding_window,
                    prefix=f"{prefix}.attn_ops.{n}",
                )
            )
        # producer (index == num_self_runners)
        attn_ops.append(
            Attention(
                cross_q_heads,
                cross_head_dim,
                cross_scale,
                num_kv_heads=cross_kv_heads,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=self.producer_target,
            )
        )
        # cross consumers share the producer cache
        for j in range(1, self.n_cross_layers):
            attn_ops.append(
                Attention(
                    cross_q_heads,
                    cross_head_dim,
                    cross_scale,
                    num_kv_heads=cross_kv_heads,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    kv_sharing_target_layer_name=self.producer_target,
                    prefix=f"{prefix}.attn_ops.{producer_idx + j}",
                )
            )
        self.attn_ops = nn.ModuleList(attn_ops)

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = (
            make_empty_intermediate_tensors_factory(
                ["hidden_states"], config.hidden_size
            )
        )

        logger.info(
            "YOCO KV layout: %d self caches (universal_loop=%d x %d layers) + 1 "
            "cross producer + %d cross consumers = %d KV-allocating attention "
            "layers.",
            self.num_self_runners,
            self.universal_loop,
            self.n_self_layers,
            self.n_cross_layers - 1,
            self.num_self_runners + 1,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        # fp32 residual stream (matches the training reference).
        h = hidden_states.float()

        # Self-decoder: shared weights, distinct caches per (pass, layer).
        for p in range(self.universal_loop):
            for i in range(self.n_self_layers):
                attn = self.attn_ops[p * self.n_self_layers + i]
                h = self.layers[i](positions, h, attn)

        # Boundary: compute the single shared cross K/V once (NoPE).
        hn = self.yoco_norm(h.to(torch.bfloat16))
        yk, _ = self.k_proj(hn)
        yv, _ = self.v_proj(hn)

        # Cross-decoder: layer n_self_layers is the producer, the rest consume.
        for j in range(self.n_cross_layers):
            i = self.n_self_layers + j
            attn = self.attn_ops[self.num_self_runners + j]
            h = self.layers[i](positions, h, attn, yk, yv)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": h})

        return self.norm(h.to(torch.bfloat16))


class YOCOForCausalLM(nn.Module, SupportsPP):
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.model = YOCOModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits.float() if logits is not None else None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        config = self.config
        n_self_layers = config.n_layers - config.yoco_cross_layers
        num_experts = config.moe_expert_num
        moe_ffn = config.moe_ffn_dim
        shared_ffn = config.d_shared_expert
        hidden = config.hidden_size

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        def load_default(name: str, w: torch.Tensor) -> None:
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, w)
            loaded_params.add(name)

        for name, w in weights:
            # Fused routed experts: (E*2F, H) / (E*H, F) -> per-expert shards.
            if name.endswith("mlp.experts.w13_weight"):
                param = params_dict[name]
                wl = param.weight_loader
                we = w.view(num_experts, 2 * moe_ffn, hidden)
                for e in range(num_experts):
                    wl(param, we[e][:moe_ffn], name, "w1", e)  # gate
                    wl(param, we[e][moe_ffn:], name, "w3", e)  # up
                loaded_params.add(name)
                continue
            if name.endswith("mlp.experts.w2_weight"):
                param = params_dict[name]
                wl = param.weight_loader
                we = w.view(num_experts, hidden, moe_ffn)
                for e in range(num_experts):
                    wl(param, we[e], name, "w2", e)
                loaded_params.add(name)
                continue

            # Shared expert fused gate_up (pre-fused [gate; up]) -> two shards.
            if name.endswith("mlp.shared_experts.gate_up_proj.weight"):
                param = params_dict[name]
                wl = param.weight_loader
                wl(param, w[:shared_ffn], 0)
                wl(param, w[shared_ffn:], 1)
                loaded_params.add(name)
                continue

            # Self-decoder attention: fuse q/k/v_proj into qkv_proj.
            if ".self_attn." in name and (
                name.endswith("self_attn.q_proj.weight")
                or name.endswith("self_attn.k_proj.weight")
                or name.endswith("self_attn.v_proj.weight")
            ):
                layer_idx = extract_layer_index(name)
                shard = name.rsplit(".", 2)[-2]  # q_proj / k_proj / v_proj
                if layer_idx < n_self_layers:
                    shard_id = {"q_proj": "q", "k_proj": "k", "v_proj": "v"}[shard]
                    target = name.replace(f"self_attn.{shard}", "self_attn.qkv_proj")
                    param = params_dict[target]
                    param.weight_loader(param, w, shard_id)
                    loaded_params.add(target)
                    continue
                # Cross layer: q-only, load directly.
                load_default(name, w)
                continue

            load_default(name, w)

        return loaded_params
