# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os  # [shortlist]

import numpy as np  # [shortlist]
import torch  # [shortlist]
import torch.nn as nn

from vllm.model_executor.layers.quantization.online import nvfp4 as _nvfp4  # [shortlist]
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # [shortlist]
    weight_amax,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (  # [shortlist]
    ParallelLMHead,
)
from vllm.model_executor.model_loader.reload.layerwise import (  # [shortlist]
    get_layerwise_info,
)
from vllm.model_executor.utils import replace_parameter  # [shortlist]
from vllm.utils.torch_utils import set_default_torch_dtype  # [shortlist]
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    get_target_lm_head,  # [shortlist]
    load_eagle_model,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class _ShortlistNvfp4Method(_nvfp4.Nvfp4WeightOnlyOnlineLinearMethod):  # [shortlist]
    """Stock nvfp4.py:135-152, but with the FULL head's amax as global scale,
    so each shortlist row gets the codes/block scales it has in the full copy."""

    full_amax: torch.Tensor

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        packed, scales, global_scale = _nvfp4._quantize_nvfp4(
            layer.weight.data, self.full_amax
        )
        replace_parameter(layer, "weight", packed)
        replace_parameter(layer, "weight_scale", scales)
        replace_parameter(layer, "weight_global_scale", global_scale)
        self.kernel.process_weights_after_loading(layer)
        layer._already_called_process_weights_after_loading = True


class MTPSpeculator(TargetDependentARSpeculator):
    share_mtp_topk_indices: bool = False
    _shortlist: torch.Tensor | None = None  # [shortlist] sorted token ids [N]
    _shortlist_full: torch.Tensor | None = None  # [shortlist] [max_reqs, V] -inf

    def _install_shortlist(self, draft_model, target_model) -> None:  # [shortlist]
        path = os.environ.get("QWEN4_DRAFT_SHORTLIST")
        if not path:
            return
        spec = self.vllm_config.speculative_config
        assert spec.draft_lm_head_quantization == "nvfp4", "shortlist needs nvfp4"
        lang = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        src = get_target_lm_head(target_model, lang)
        w = src.weight.data  # target BF16 head: read only, never modified
        raw = np.load(path) if path.endswith(".npy") else torch.load(path)
        ids = torch.as_tensor(raw, dtype=torch.int64).flatten().to(w.device)
        n = ids.numel()
        assert n % 64 == 0, "Marlin tile: shortlist size must be a multiple of 64"
        assert bool((ids[1:] > ids[:-1]).all()), "shortlist must be sorted, unique"
        assert int(ids[0]) >= 0 and int(ids[-1]) < min(self.vocab_size, w.shape[0])
        assert src.tp_size == 1 and w.dtype == self.dtype == torch.bfloat16
        with set_default_torch_dtype(w.dtype):  # as lm_head.py:250 does
            method = _ShortlistNvfp4Method()
            head = ParallelLMHead(
                n, src.embedding_dim, params_dtype=w.dtype, padding_size=64,
                prefix=src.prefix, disable_tp=src.disable_tp, quant_method=method,
            )
        method.full_amax = weight_amax(w).float().reshape(1)
        # A private BF16 copy of the N rows (freed by the repack below).
        head.weight = nn.Parameter(w.index_select(0, ids), requires_grad=False)
        method.process_weights_after_loading(head)
        get_layerwise_info(head).reset()  # as lm_head.py:291 does
        del draft_model.lm_head  # the full-vocab quantized copy
        draft_model.lm_head = head
        self._shortlist = ids
        self._shortlist_full = torch.full(
            (self.max_num_reqs, self.vocab_size), float("-inf"),
            dtype=w.dtype, device=w.device,
        )

    def compute_draft_logits(self, hidden_states, spec_step_idx):  # [shortlist]
        logits = self.model.compute_logits(hidden_states)
        if self._shortlist is None:
            return logits
        # Static shapes, device-only: safe inside the draft CUDA graphs. Columns
        # outside S are never written, so they stay -inf (q = 0 there).
        full = self._shortlist_full[: logits.shape[0]]
        full.index_copy_(1, self._shortlist, logits)
        return full

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_model = load_eagle_model(target_model, self.vllm_config)
        if hasattr(draft_model.model, "set_prefill_rows"):
            # bind before capture; replay reads the indices updated in place
            # by prepare_prefill_inputs, including rejected and padded rows.
            draft_model.model.set_prefill_rows(self.last_token_indices)
        spec_config = self.vllm_config.speculative_config
        draft_hf_config = (
            spec_config.draft_model_config.hf_config
            if spec_config is not None
            else None
        )
        # Detect index_share_for_mtp_iteration. When True, the proposer
        # toggles skip_topk so step 0 computes MTP's own indices and
        # steps 1+ reuse them.
        self.share_mtp_topk_indices = (
            self.vllm_config.parallel_config.prefill_context_parallel_size == 1
            and getattr(draft_hf_config, "index_share_for_mtp_iteration", False)
            and hasattr(draft_model.model, "set_skip_topk")
            and hasattr(draft_model.model, "compact_topk_indices")
        )
        self._install_shortlist(draft_model, target_model)  # [shortlist]
        return draft_model

    def on_prefill_begin(self, num_reqs: int) -> None:
        # Step 0 computes its own top-k. Unconditional, so a step that died
        # midway cannot leave reuse mode on.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)

    def on_prefill_end(self, num_reqs: int) -> None:
        # Step 0 (prefill) wrote topk indices for every query token in the
        # multi-token batch. Compact them down to each request's last token so
        # steps 1+ can reuse them from the shared buffer.
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1:
            self.model.model.compact_topk_indices(self.last_token_indices[:num_reqs])

    def on_multi_step_decode_begin(self, num_reqs: int) -> None:
        # Switch to reuse mode so draft steps 1+ skip the indexer op and read
        # the indices that step 0 wrote into the shared buffer.
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(True)

    def on_multi_step_decode_end(self, num_reqs: int) -> None:
        if self.share_mtp_topk_indices:
            self.model.model.set_skip_topk(False)
