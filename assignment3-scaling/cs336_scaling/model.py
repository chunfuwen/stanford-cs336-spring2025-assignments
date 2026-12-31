from __future__ import annotations

import json
import logging
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class BasicsTransformerLM(nn.Module):
    """A Transformer language model.

    Args:
        vocab_size: int
            The number of unique items in the output vocabulary to be predicted.
        context_length: int,
            The maximum number of tokens to process at once.
        d_model: int
            The dimensionality of the model embeddings and sublayer outputs.
        num_layers: int
            The number of Transformer layers to use.
        num_heads: int
            Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff: int
            Dimensionality of the feed-forward inner-layer (section 3.3).
        attn_pdrop: Optional[Float], default is None.
            If given, drop-out the attention probabilities with this rate.
        residual_pdrop: Optional[Float], default is None.
            If given, apply dropout to output of each sub-layer, before it is added to the
            sub-layer input and normalized (section 5.4).

    Returns:
        FloatTensor of shape `(batch_size, sequence_length, d_model)`.
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        attn_pdrop: Optional[float] = None,
        residual_pdrop: Optional[float] = None,
        moe_num_experts: int = 1,
        moe_top_k: int = 1,
    ):
        if moe_num_experts < 1:
            raise ValueError(
                f"moe_num_experts must be >= 1, got {moe_num_experts}"
            )
        if not 1 <= moe_top_k <= moe_num_experts:
            raise ValueError(
                f"moe_top_k must be in [1, {moe_num_experts}], got {moe_top_k}"
            )
        # Store the model configuration for serialization / deserialization
        self.config = {
            k: v
            for k, v in locals().items()
            if k != "self" and not (k.startswith("__") and k.endswith("__"))
        }
        super().__init__()
        self.context_length = context_length
        self.d_model = d_model
        self.token_embeddings = nn.Embedding(vocab_size, d_model)
        self.position_embeddings = nn.Embedding(context_length, d_model)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    attn_pdrop=attn_pdrop,
                    residual_pdrop=residual_pdrop,
                    moe_num_experts=moe_num_experts,
                    moe_top_k=moe_top_k,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = nn.LayerNorm(d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.residual_pdrop = residual_pdrop
        # report number of parameters
        logger.info(
            "number of non-embedding parameters: %.2fM" % (self.get_num_params() / 1e6,)
        )

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the token and position embeddings get subtracted.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.position_embeddings.weight.numel()
            n_params -= self.token_embeddings.weight.numel()
        return n_params

    def get_num_active_params(self, non_embedding=True):
        """Return parameters used per token when MoE routing is active.

        For dense models this equals ``get_num_params``. For MoE layers, only
        the top-k routed experts are active for each token, though all expert
        parameters remain stored in memory.
        """
        n_params = self.get_num_params(non_embedding=non_embedding)
        inactive = 0
        for layer in self.layers:
            ffn = layer.ffn
            if isinstance(ffn, MoEFFN) and ffn.num_experts > ffn.top_k:
                expert_params = sum(
                    p.numel() for p in ffn.experts[0].parameters()
                )
                inactive += (ffn.num_experts - ffn.top_k) * expert_params
        return n_params - inactive

    def forward_with_aux(self, x: torch.LongTensor):
        """Forward pass returning ``(logits, aux_loss)``.

        ``aux_loss`` is the average MoE load-balancing loss across layers and is
        a zero scalar for dense models.
        """
        _, sequence_length = x.size()
        # (batch size, sequence_length, d_model)
        # NOTE: paper mentions "In the embedding layers, we multiply those
        # weights by sqrt(d_model)", but we aren't doing that here.
        embedded_tokens = self.token_embeddings(x)

        # Shape: (1, sequence_length)
        positions = torch.arange(
            0, sequence_length, dtype=torch.long, device=x.device
        ).unsqueeze(0)
        # (1, sequence_length, d_model)
        embedded_positions = self.position_embeddings(positions)
        # (batch size, sequence_length, d_model)
        x = embedded_tokens + embedded_positions
        if self.residual_pdrop:
            # (batch size, sequence_length, d_model)
            x = F.dropout(x, self.residual_pdrop, training=self.training)
        aux_losses = []
        for layer in self.layers:
            # (batch size, sequence_length, d_model)
            x = layer(x, aux_losses=aux_losses)
        # (batch size, sequence_length, d_model)
        x = self.ln_final(x)
        # (batch size, sequence_length, vocab_size)
        logits = self.lm_head(x)
        if aux_losses:
            aux_loss = torch.stack(aux_losses).mean()
        else:
            aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        return logits, aux_loss

    def forward(self, x: torch.LongTensor):
        """
        Args:
            x: LongTensor of shape `(batch_size, sequence_length)`.
                Input IDs for language modeling.

        Returns: A FloatTensor of shape
            (batch size, sequence_length, vocab_size) with the predicted next-word
            distribution for each token).
        """
        return self.forward_with_aux(x)[0]

    @torch.no_grad()
    def generate(
        self,
        x: torch.LongTensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ):
        """
        Args:
            x: LongTensor of shape `(1, sequence_length,)` or `(sequence_length, )`.
                Input IDs to condition on when generating.
            max_new_tokens: int
                Maximum number of tokens to generate.
            temperature: float
                Temperature to use during generation.
            top_k: int
                If provided, only sample from the `top_k` vocab items (by probability).
            eos_token_id: int
                If provided, stop generation when we generate this ID.

        Returns: A LongTensor of shape (max_new_tokens,) with the generated model output.
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        original_sequence_length = x.size(-1)
        for _ in range(max_new_tokens):
            # Take the last `context_length` tokens if the input is
            # beyond the model's context length
            x = x[:, -self.context_length :] if x.size(1) > self.context_length else x
            # Get the logits from the model
            logits = self.forward(x)
            # Take the logits for the next token
            next_token_logits = logits[:, -1]
            # apply temperature scaling
            temperature_scaled_next_token_logits = next_token_logits / temperature
            # If top-k is provided, take the tokens with the highest score
            if top_k:
                topk_values, _ = torch.topk(
                    temperature_scaled_next_token_logits,
                    min(top_k, temperature_scaled_next_token_logits.size(-1)),
                )
                # Get the score of the kth item that we kept---items with lower scores should be masked.
                threshold = topk_values[:, -1]
                topk_mask = temperature_scaled_next_token_logits < threshold
                temperature_scaled_next_token_logits.masked_fill(
                    topk_mask, float("-inf")
                )
            next_token_probabilities = F.softmax(
                temperature_scaled_next_token_logits, dim=-1
            )
            next_token_id = torch.multinomial(next_token_probabilities, 1)
            # End generation if we see the EOS token ID
            if eos_token_id is not None and next_token_id.item() == eos_token_id:
                break
            x = torch.cat((x, next_token_id), dim=-1)
        new_token_ids = x[:, original_sequence_length:]
        return new_token_ids

    @classmethod
    def from_pretrained(cls, pretrained_model_path: str):
        config_path = os.path.join(pretrained_model_path, "model_config.json")
        with open(config_path) as f:
            config = json.load(f)
        model = cls(**config)
        weights_path = os.path.join(pretrained_model_path, "model.pt")
        state_dict = torch.load(weights_path)

        # Remove _orig_mod. prefix that comes from serializing a compiled model
        unwanted_prefix = "_orig_mod."
        for k, _ in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
        model.load_state_dict(state_dict)
        return model


class TransformerBlock(nn.Module):
    """A single Transformer layer.

    This implements a single layer of the Transformer, as described in section 3.1
    of the paper.

    Args:
        d_model: int
            The dimensionality of the model embeddings and sublayer outputs.
        num_heads: int
            Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff: int
            Dimensionality of the feed-forward inner-layer (section 3.3).
        attn_pdrop: Optional[Float], default is None.
            If given, drop-out the attention probabilities with this rate.
        residual_pdrop: Optional[Float], default is None.
            If given, apply dropout to output of each sub-layer, before it is added to the
            sub-layer input and normalized (section 5.4).

    Returns:
        FloatTensor of shape `(batch_size, sequence_length, d_model)`.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        attn_pdrop: Optional[float] = None,
        residual_pdrop: Optional[float] = None,
        moe_num_experts: int = 1,
        moe_top_k: int = 1,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=attn_pdrop if attn_pdrop else 0.0,
            bias=False,
            add_bias_kv=False,
            add_zero_attn=False,
            kdim=None,
            vdim=None,
            batch_first=True,
        )
        self.ln1 = nn.LayerNorm(d_model, bias=False)
        if moe_num_experts > 1:
            self.ffn = MoEFFN(
                d_model=d_model,
                d_ff=d_ff,
                num_experts=moe_num_experts,
                top_k=moe_top_k,
            )
        else:
            self.ffn = FFN(d_model=d_model, d_ff=d_ff)
        self.ln2 = nn.LayerNorm(d_model, bias=False)
        self.residual_pdrop = residual_pdrop

    def forward(self, x: torch.FloatTensor, aux_losses: Optional[list] = None):
        """
        Args:
            x: FloatTensor of shape `(batch_size, sequence_length, d_model)`.
                The input to process with the Transformer block.
            aux_losses: Optional list collecting per-layer MoE auxiliary losses.

        Returns:
            FloatTensor of shape `(batch_size, sequence_length, d_model)`.
        """
        # NOTE: this is a pre-norm Transformer, and differs from the original
        # description in the paper.
        # Apply the multi-head self-attention sublayer
        x_ln = self.ln1(x)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            x.size(1), device=x.device, dtype=x.dtype
        )
        x_attn = self.attn(
            x_ln, x_ln, x_ln, need_weights=False, attn_mask=causal_mask, is_causal=True
        )[0]
        if self.residual_pdrop is not None:
            x_attn = F.dropout(x_attn, self.residual_pdrop, training=self.training)
        attn_sublayer_output = x + x_attn

        # Apply the feed-forward sublayer
        ffn_input = self.ln2(attn_sublayer_output)
        if isinstance(self.ffn, MoEFFN):
            x_ffn, aux_loss = self.ffn.forward_with_aux(ffn_input)
            if aux_losses is not None:
                aux_losses.append(aux_loss)
        else:
            x_ffn = self.ffn(ffn_input)
        if self.residual_pdrop is not None:
            x_ffn = F.dropout(x_ffn, self.residual_pdrop, training=self.training)
        ffn_sublayer_output = attn_sublayer_output + x_ffn
        return ffn_sublayer_output


class FFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.w1(x)
        x = F.gelu(x)
        x = self.w2(x)
        return x


class MoEFFN(nn.Module):
    """Top-k sparse mixture-of-experts feed-forward network.

    Each token is routed independently to its top-k experts by a learned linear
    router. The expert outputs are combined with normalized router weights.
    A Switch-style load-balancing auxiliary loss encourages uniform routing.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        num_experts: int,
        top_k: int = 1,
    ):
        super().__init__()
        if num_experts < 2:
            raise ValueError("MoEFFN requires num_experts >= 2")
        if not 1 <= top_k <= num_experts:
            raise ValueError(
                f"top_k must be in [1, {num_experts}], got {top_k}"
            )
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.experts = nn.ModuleList(
            [FFN(d_model=d_model, d_ff=d_ff) for _ in range(num_experts)]
        )

    def forward_with_aux(self, x: torch.Tensor):
        original_shape = x.shape
        flat = x.reshape(-1, self.d_model)
        num_tokens = flat.size(0)

        router_logits = self.router(flat)
        router_probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_indices = torch.topk(
            router_probs, k=self.top_k, dim=-1
        )
        # Normalize mixture weights over the selected top-k experts.
        topk_probs = topk_probs / (
            topk_probs.sum(dim=-1, keepdim=True) + 1e-9
        )

        output = torch.zeros_like(flat)
        for slot in range(self.top_k):
            slot_indices = topk_indices[:, slot]
            slot_weights = topk_probs[:, slot]
            for expert_id, expert in enumerate(self.experts):
                mask = slot_indices == expert_id
                if not bool(mask.any().item()):
                    continue
                token_indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
                expert_out = expert(flat.index_select(0, token_indices))
                weighted = expert_out * slot_weights.index_select(
                    0, token_indices
                ).unsqueeze(-1)
                output = output.index_add(0, token_indices, weighted)

        # Switch-style auxiliary load-balancing loss (differentiable in P_e).
        counts = torch.bincount(
            topk_indices.reshape(-1), minlength=self.num_experts
        ).to(device=flat.device, dtype=router_probs.dtype)
        fraction = counts / (num_tokens * self.top_k)
        mean_prob = router_probs.mean(dim=0)
        aux_loss = self.num_experts * torch.sum(fraction * mean_prob)

        return output.reshape(original_shape), aux_loss

    def forward(self, x: torch.Tensor):
        return self.forward_with_aux(x)[0]
