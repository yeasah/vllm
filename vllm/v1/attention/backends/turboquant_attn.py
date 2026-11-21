# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TurboQuant attention backend for vLLM.

Prefill: Standard scaled dot-product attention on uncompressed K/V,
         then quantize K and store K+V into combined cache slot.
Decode:  Compute TQ attention scores from compressed cache,
         unpack FP16 values, softmax + weighted sum.

Cache layout (no leading 2 dimension):
  (num_blocks, block_size, num_kv_heads, slot_size)
  where slot_size = key_packed_size + value_fp16_size

Per-head per-position slot layout:
  [key_packed (kps bytes) | value_fp16 (D*2 bytes)]
  For turboquant_k3v4_nc head_dim=256: [100 bytes key | 512 bytes value] = 612
"""

import contextlib
import functools
import math
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from vllm.config import get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.turboquant.centroids import (
    get_centroids,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.fa_utils import (
    get_flash_attn_version,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

# FlyDSL TurboQuant decode (AMD gfx950). Auto-selected when FlyDSL is available
# for eligible layers (SoA store + FlyDSL decode + SoA-aware continuation);
# non-gfx950 or ineligible layers use the SoA Triton decode.
from vllm.v1.attention.ops.flydsl_turboquant_decode import (
    flydsl_turboquant_decode_attention,
    is_flydsl_available,
    is_flydsl_gqa6_available,
)
from vllm.v1.attention.ops.triton_turboquant_decode import (
    _tq_full_dequant_kv,
    _use_fp8_e4b15,
    _use_mse_gqa,
    triton_turboquant_decode_attention,
)
from vllm.v1.attention.ops.triton_turboquant_store import triton_turboquant_store
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

logger = init_logger(__name__)

_HAS_FLASH_ATTN = is_flash_attn_varlen_func_available()
if _HAS_FLASH_ATTN:
    from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func

# Stage 1 runs one program per (batch, head, KV split), so small decode batches
# use more KV splits to fill the GPU. The grouped MSE-key kernel runs one
# program per KV head, not per query head, so it uses more. The split count
# depends only on the batch size, so it is fixed per captured CUDA graph.
_DECODE_SPLIT_FACTORS = ((16, 4), (32, 2))  # (max batch size, factor)
_GQA_DECODE_SPLIT_FACTORS = ((4, 4), (16, 2))


def _decode_split_factors(
    is_turboquant: bool, grouped: bool = False
) -> tuple[tuple[int, int], ...]:
    """Split tiers of the Triton decode on CUDA (`grouped`: the grouped MSE-key
    stage 1). FlyDSL (ROCm), other platforms and UltraQuant keep
    tq_max_kv_splits_for_cuda_graph splits."""
    if not (is_turboquant and current_platform.is_cuda()):
        return ()
    return _GQA_DECODE_SPLIT_FACTORS if grouped else _DECODE_SPLIT_FACTORS


def _decode_kv_splits(
    batch_size: int, max_num_kv_splits: int, factors: tuple[tuple[int, int], ...]
) -> int:
    for max_batch, factor in factors:
        if batch_size <= max_batch:
            return max_num_kv_splits * factor
    return max_num_kv_splits


def _max_decode_split_rows(
    max_batch: int, max_num_kv_splits: int, factors: tuple[tuple[int, int], ...]
) -> int:
    """Largest batch x splits product decode can request, for buffer sizing."""
    sizes = {max_batch} | {min(max_batch, b) for b, _ in factors}
    return max(b * _decode_kv_splits(b, max_num_kv_splits, factors) for b in sizes)


# Continuation prefill: for small continuation chunks (q_len ≤ threshold),
# use the TQ decode kernel directly instead of full-dequant + flash_attn.
# do_kv_cache_update already stored all tokens to TQ cache, so the decode
# kernel can read them efficiently. This avoids O(cached_len) dequant work
# per continuation, eliminating the O(N²/chunk_size) collapse at long context.
_CONTINUATION_DECODE_THRESHOLD = 128


def _soa_imports():
    """Lazy import of the HIP-free SoA Triton subset (store / dequant / decode).

    Kept lazy so the default (FlyDSL-off) path never imports these modules.
    """
    from vllm.v1.attention.ops.turboquant_soa.triton_turboquant_decode import (
        _tq_full_dequant_kv as soa_dequant,
    )
    from vllm.v1.attention.ops.turboquant_soa.triton_turboquant_store import (
        triton_turboquant_store as soa_store,
    )
    from vllm.v1.attention.ops.turboquant_soa.triton_turboquant_unified_attention import (  # noqa: E501
        triton_turboquant_decode_attention_soa as soa_decode,
    )

    return soa_store, soa_dequant, soa_decode


def _build_hadamard(d: int, device_str: str) -> torch.Tensor:
    """Orthonormal Hadamard matrix (Sylvester construction), cached per (d, device).

    Precomputed D×D matrix enables matmul-based WHT — single cuBLAS GEMM
    instead of log2(D) butterfly kernel launches. 64KB for D=128.
    """
    # Normalize device string so "cuda" and "cuda:0" hit the same cache entry.
    return _build_hadamard_cached(d, str(torch.device(device_str)))


@functools.cache
def _build_hadamard_cached(d: int, device_str: str) -> torch.Tensor:
    H = torch.tensor([[1.0]])
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / math.sqrt(d)).to(torch.device(device_str))


class TurboQuantAttentionBackend(AttentionBackend):
    """Attention backend using TurboQuant KV-cache compression."""

    accept_output_buffer: bool = True
    forward_includes_kv_cache_update: bool = False

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "turboquant_k8v4",
        "turboquant_4bit_nc",
        "turboquant_k3v4_nc",
        "turboquant_3bit_nc",
    ]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """TurboQuant packs K+V into one slot per head."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_turboquant:
            return spec
        from vllm.model_executor.layers.quantization.turboquant.config import (
            TurboQuantConfig,
        )

        # KVQuantMode member names mirror the preset strings.
        tq = TurboQuantConfig.from_cache_dtype(
            spec.kv_quant_mode.name.lower(), spec.head_size
        )
        return replace(spec, state_content_bytes=tq.slot_size_aligned)

    @staticmethod
    def get_name() -> str:
        return "TURBOQUANT"

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC,)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [16, 32, 64, 128]

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        return False

    @staticmethod
    def get_impl_cls() -> type["TurboQuantAttentionImpl"]:
        return TurboQuantAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["TurboQuantMetadataBuilder"]:
        return TurboQuantMetadataBuilder

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        if kv_cache_dtype is None:
            return False
        return kv_cache_dtype.startswith("turboquant_")

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        # head_size from spec is effective_head_size (padded_slot//2),
        # not the model's actual head_dim. Accept any positive value.
        return head_size > 0


@dataclass
class TurboQuantMetadata(AttentionMetadata):
    """Metadata for TurboQuant attention."""

    seq_lens: torch.Tensor  # (num_reqs,) — total context length per request
    slot_mapping: torch.Tensor  # (num_tokens,) — cache slot for each token
    block_table: torch.Tensor  # (num_reqs, max_num_blocks)
    query_start_loc: torch.Tensor  # (num_reqs + 1,) — cu_seqlens for queries
    num_actual_tokens: int = 0  # actual tokens (excluding padding)
    max_query_len: int = 0  # longest query in batch
    max_seq_len: int = 0  # longest context in batch
    is_prefill: bool = False
    num_decodes: int = 0  # number of decode requests (first in batch)
    num_decode_tokens: int = 0  # tokens from decode requests
    # CPU-resident copies used by the prefill path for per-request iteration
    # without per-step D2H syncs.
    query_start_loc_cpu: torch.Tensor | None = None
    seq_lens_cpu: torch.Tensor | None = None


class TurboQuantMetadataBuilder(AttentionMetadataBuilder[TurboQuantMetadata]):
    """Builds TurboQuantMetadata from scheduler output."""

    kv_cache_spec: AttentionSpec
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=False)
        self._reserve_workspace()

    def _reserve_workspace(self) -> None:
        if not is_workspace_manager_initialized():
            return

        scheduler_config = self.vllm_config.scheduler_config
        model_config = self.vllm_config.model_config
        parallel_config = self.vllm_config.parallel_config

        max_num_reqs = scheduler_config.max_num_seqs
        num_heads = model_config.get_num_attention_heads(parallel_config)
        num_kv_heads = self.kv_cache_spec.num_kv_heads
        head_size = self.kv_cache_spec.head_size
        max_num_splits = (
            self.vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph
        )

        quant_mode = self.kv_cache_spec.kv_quant_mode
        grouped = False
        if quant_mode.is_turboquant:
            from vllm.model_executor.layers.quantization.turboquant.config import (
                TurboQuantConfig,
            )

            tq = TurboQuantConfig.from_cache_dtype(quant_mode.name.lower(), head_size)
            grouped = _use_mse_gqa(tq.key_fp8, num_heads // num_kv_heads, head_size)
        factors = _decode_split_factors(quant_mode.is_turboquant, grouped)
        if factors:  # sized by bytes for the largest batch x splits product
            mid_o_rows = _max_decode_split_rows(max_num_reqs, max_num_splits, factors)
            mid_o = (mid_o_rows, num_heads, 1, head_size + 1)
        else:
            mid_o = (max_num_reqs, num_heads, max_num_splits, head_size + 1)
        current_workspace_manager().get_simultaneous(
            (mid_o, torch.float32),
            ((max_num_reqs, num_heads, head_size), model_config.dtype),
            ((max_num_reqs, num_heads), torch.float32),
        )

        reserve_continuation_prefill = (
            scheduler_config.enable_chunked_prefill
            and scheduler_config.max_num_batched_tokens > _CONTINUATION_DECODE_THRESHOLD
        )
        if not reserve_continuation_prefill:
            return

        max_cached_len = max(0, model_config.max_model_len - 1)
        alloc_len = round_up(max_cached_len, self.kv_cache_spec.block_size)
        cache_buf_shape = (1, num_kv_heads, alloc_len, head_size)
        # The chunked path sizes its buffers by the slab, so its reservation is
        # a byte budget and not a shape: it carves its own views out of this,
        # from its own head_size, which the spec's padded one only ever
        # over-states. Reserving by bytes is what keeps the two sides from
        # having to agree on a token count derived from different dimensions.
        budget = (
            max(0, self.vllm_config.attention_config.tq_prefill_workspace_mib)
            * 1024
            * 1024
        )
        if budget and _HAS_FLASH_ATTN:
            # Cap by what a slab covering the whole declared context would
            # cost, so a short context reserves less than the budget allows.
            # The cap has to be priced in the *chunked* layout, not the
            # monolithic one: that layout carries two more buffers per token
            # (the rotated keys, and the copy laid out for flash-attention),
            # so pricing the cap the monolithic way would under-reserve for
            # any model whose declared context lands between the two, and
            # the first long prefill would hit the workspace lock. The spec's
            # head_size only ever overstates the impl's, and the rotated
            # buffer is counted even for fp8 keys, which do not have one.
            chunked_bytes = alloc_len * num_kv_heads * head_size * (
                2 * 2 + 2 + 2 * model_config.dtype.itemsize
            )
            # The merge's fp32 partials -- the running output and one slab's
            # output widened to fp32 -- are sized by the query chunk, not the
            # context, so they are priced at the largest chunk the scheduler
            # can hand us. Unreserved, they were invisible to the memory
            # profile and pushed a 32K continuation past the utilization cap.
            partial_bytes = (
                2
                * scheduler_config.max_num_batched_tokens
                * num_heads
                * head_size
                * torch.float32.itemsize
            )
            # Slack covers get_simultaneous' 256-byte alignment per buffer.
            current_workspace_manager().get_simultaneous(
                (((min(budget, chunked_bytes) + partial_bytes + 2048,)), torch.uint8),
            )
            return

        current_workspace_manager().get_simultaneous(
            (cache_buf_shape, torch.float16),
            (cache_buf_shape, torch.float16),
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> TurboQuantMetadata:
        attn_metadata = self.build(0, common_attn_metadata)
        # Set seq_lens to 1 so CUDA graph capture is fast
        # (real seq_lens are filled at replay time).
        attn_metadata.seq_lens.fill_(1)
        return attn_metadata

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        """Build TurboQuantMetadata from common attention metadata."""
        cam = common_attn_metadata

        # With reorder_batch_threshold=1, the model runner guarantees
        # decodes come first in the batch. split_decodes_and_prefills
        # finds the boundary (operates on CPU tensors — no GPU sync).
        assert self.reorder_batch_threshold is not None
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )

        return TurboQuantMetadata(
            seq_lens=cam.seq_lens,
            slot_mapping=cam.slot_mapping,
            block_table=cam.block_table_tensor,
            query_start_loc=cam.query_start_loc,
            num_actual_tokens=cam.num_actual_tokens,
            max_query_len=cam.max_query_len,
            max_seq_len=cam.max_seq_len,
            is_prefill=(cam.max_query_len > 1),
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            query_start_loc_cpu=cam.query_start_loc_cpu,
            seq_lens_cpu=cam.seq_lens_cpu_upper_bound,
        )


class TurboQuantAttentionImpl(AttentionImpl["TurboQuantMetadata"]):
    """TurboQuant attention implementation.

    Vectorized PyTorch: batch quantize/store, vectorized bit-unpack
    decode with einsum scores and value gather.
    """

    supports_quant_query_input: bool = False

    # Lazily populated before cudagraph capture (FlyDSL decode path only).
    _arange_cache: torch.Tensor
    _cu_2: torch.Tensor

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs,
    ):
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_groups = num_heads // self.num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype

        from vllm.model_executor.layers.quantization.turboquant.config import (
            TurboQuantConfig,
        )

        self.tq_config = TurboQuantConfig.from_cache_dtype(kv_cache_dtype, head_size)

        # Pre-compute kernel constants from config (avoid repeated arithmetic)
        cfg = self.tq_config
        self._mse_bytes = (
            math.ceil(head_size * cfg.key_mse_bits / 8)
            if not cfg.key_fp8
            else head_size
        )
        self._val_data_bytes = math.ceil(head_size * cfg.effective_value_quant_bits / 8)

        # Detect flash-attn version (FA2/3/4) for prefill paths.
        self.fa_version = get_flash_attn_version(head_size=head_size)

        # Fixed NUM_KV_SPLITS (grid dims must be constant for cudagraph,
        # and benchmarks show no regression vs dynamic in eager mode).
        vllm_config = get_current_vllm_config()
        self.max_num_kv_splits = (
            vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph
        )

        # FlyDSL decode state. Auto-enabled on gfx950 when FlyDSL is available.
        self.sliding_window = sliding_window
        self.sinks = kwargs.get("sinks")
        # Cache max_model_len now (config is available at __init__ but NOT
        # during CUDA-graph capture when _ensure_on_device is re-entered).
        self._max_model_len = vllm_config.model_config.max_model_len
        # Continuation-prefill dequant budget. Read here for the same reason
        # as max_model_len: the config is not available during graph capture.
        self._prefill_workspace_bytes = (
            max(0, vllm_config.attention_config.tq_prefill_workspace_mib) * 1024 * 1024
        )
        # SoA store is required by the FlyDSL decode/continuation path, so it
        # tracks FlyDSL availability (single switch for the whole pipeline).
        self._use_flydsl = is_flydsl_available()
        self._soa_store = self._use_flydsl
        self._split_factors = _decode_split_factors(
            True, _use_mse_gqa(self.tq_config.key_fp8, self.num_kv_groups, head_size)
        )

    def _flash_attn_varlen(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        causal: bool = True,
        return_softmax_lse: bool = False,
    ):
        kwargs: dict[str, Any] = {}
        # fa_utils.get_flash_attn_version() returns None on backends that
        # should not pass an explicit fa_version kwarg.
        if self.fa_version is not None:
            kwargs["fa_version"] = self.fa_version
        return flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=causal,
            return_softmax_lse=return_softmax_lse,
            **kwargs,
        )

    def _ensure_on_device(self, layer, device):
        """One-time derivation of TQ buffers (rotation matrix, midpoints).

        The Hadamard rotation is shared across all layers: random sign
        flips do not improve Lloyd-Max quantization quality because the
        quantizer is symmetric around zero (sign-flipping a coordinate
        maps it to the mirror centroid with identical distortion).
        """
        if self._soa_store:
            # CUDA-graph capture safety for the FlyDSL decode path on ROCm.
            # (1) Pre-allocate _arange_cache / _cu_2 BEFORE any capture; lazy
            #     allocation during graph replay lands in the HIP graph memory
            #     pool and yields stale addresses (GPU fault / garbage).
            # (2) Pre-warm the WorkspaceManager to its max size before capture
            #     so mid-capture growth cannot invalidate pointers baked into
            #     already-captured batch sizes.
            _max_len = self._max_model_len
            _already_ok = (
                hasattr(self, "_arange_cache")
                and self._arange_cache.device.type == str(device).split(":")[0]
                and self._arange_cache.shape[0] >= _max_len + 2
            )
            if not _already_ok:
                self._arange_cache = torch.arange(
                    0, _max_len + 2, device=device, dtype=torch.int32
                )
            if not hasattr(self, "_cu_2") or self._cu_2.device != torch.device(device):
                self._cu_2 = torch.zeros(2, device=device, dtype=torch.int32)
            if (
                is_workspace_manager_initialized()
                and not current_workspace_manager().is_locked()
            ):
                B_max = self._max_capture_batch_size()
                D = self.head_size
                Hq = self.num_heads
                S = self.max_num_kv_splits
                _pre_warm_bytes = (
                    B_max * Hq * (S * (D + 1) + D) * 4  # fp32 mid_o + fp32 lse
                    + B_max * Hq * D * 2  # query-dtype output (bf16 = 2 B)
                    + 512  # alignment padding
                )
                with contextlib.suppress(AssertionError):
                    current_workspace_manager().get_simultaneous(
                        ((_pre_warm_bytes,), torch.uint8)
                    )

        if not hasattr(layer, "_tq_cached"):
            D = self.head_size

            # Pure Hadamard: orthonormal + symmetric (H = H^T), enabling
            # in-kernel butterfly fusion and trivial inverse for continuation.
            H = _build_hadamard(D, str(device))
            layer._tq_PiT = H
            layer._tq_Pi = H
            # fp16 copy for rotation in continuation prefill path
            layer._tq_Pi_half = H.to(torch.float16)

            # Centroids for Lloyd-Max quantization.
            layer._tq_centroids = get_centroids(D, self.tq_config.centroid_bits).to(
                device=device, dtype=torch.float32
            )

            c_sorted, _ = layer._tq_centroids.sort()
            layer._tq_midpoints = (c_sorted[:-1] + c_sorted[1:]) / 2
            layer._tq_cached = True

    def _max_capture_batch_size(self) -> int:
        """Largest decode batch we might see at runtime (for workspace pre-warm).

        Take max(cudagraph_capture_sizes, scheduler.max_num_seqs): a forward
        pass exceeding the largest captured graph size falls back to eager,
        but the workspace is locked and that eager path can still hit batch
        sizes up to max_num_seqs. Falls back to 1024 if config is unavailable.
        """
        try:
            cfg = get_current_vllm_config()
            candidates: list[int] = []
            sizes = cfg.compilation_config.cudagraph_capture_sizes
            if sizes:
                candidates.append(int(max(sizes)))
            sched = getattr(cfg, "scheduler_config", None)
            if sched is not None and getattr(sched, "max_num_seqs", None):
                candidates.append(int(sched.max_num_seqs))
            if candidates:
                return max(candidates)
        except Exception:  # noqa: BLE001
            pass
        return 1024

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Store compressed K/V into the combined TQ cache.

        Called as a separate custom op (unified_kv_cache_update) BEFORE
        the attention forward, matching FlashAttention's split pattern.
        slot_mapping is already sliced to num_actual_tokens by the caller.
        """
        N = slot_mapping.shape[0]
        if N <= 0:
            return

        device = key.device
        self._ensure_on_device(layer, device)

        k = key[:N].view(N, self.num_kv_heads, self.head_size)
        v = value[:N].view(N, self.num_kv_heads, self.head_size)
        # (B, H, N, C) -> (B, N, H, C) for TQ kernels
        kv_cache = kv_cache.transpose(1, 2)
        self._store_kv(k, v, kv_cache, slot_mapping, layer)

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: "TurboQuantMetadata",
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = query.shape[0]

        if output is None:
            output = torch.zeros(
                num_tokens,
                self.num_heads * self.head_size,
                dtype=query.dtype,
                device=query.device,
            )

        if attn_metadata is None:
            return output.fill_(0)

        # (B, H, N, C) -> (B, N, H, C) for TQ kernels
        kv_cache = kv_cache.transpose(1, 2)

        # Slice to actual tokens
        N = attn_metadata.num_actual_tokens
        if N <= 0:
            return output.fill_(0)

        q = query[:N].view(N, self.num_heads, self.head_size)

        # Get TQ buffers, ensure on device (one-time migration).
        # Use Any-typed alias for dynamic _tq_* attrs set by _ensure_on_device.
        tq_layer: Any = layer
        device = q.device
        self._ensure_on_device(tq_layer, device)
        Pi = tq_layer._tq_Pi
        PiT = tq_layer._tq_PiT
        centroids = tq_layer._tq_centroids

        # Compute attention (KV cache was already updated by do_kv_cache_update)
        # With reorder_batch_threshold=1, decodes come first in the batch.
        # num_decodes/num_decode_tokens from metadata give the split point.
        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens

        if not attn_metadata.is_prefill:
            # Pure decode batch — fast path
            attn_out = self._decode_attention(
                q, kv_cache, attn_metadata, Pi, centroids, PiT, layer
            )
        elif num_decodes == 0:
            # Pure prefill batch
            k = key[:N].view(N, self.num_kv_heads, self.head_size)
            v = value[:N].view(N, self.num_kv_heads, self.head_size)
            attn_out = self._prefill_attention(
                q,
                k,
                v,
                kv_cache,
                attn_metadata,
                Pi,
                centroids,
                PiT,
                layer=layer,
            )
        else:
            # Mixed batch: decodes first (guaranteed by reorder_batch).
            attn_out = torch.empty(
                N, self.num_heads, self.head_size, device=device, dtype=q.dtype
            )

            # --- Decode portion (first num_decodes requests) ---
            # Use full-batch max_seq_len as safe upper bound (no GPU sync).
            decode_meta = TurboQuantMetadata(
                seq_lens=attn_metadata.seq_lens[:num_decodes],
                slot_mapping=attn_metadata.slot_mapping[:num_decode_tokens],
                block_table=attn_metadata.block_table[:num_decodes],
                query_start_loc=attn_metadata.query_start_loc[: num_decodes + 1],
                num_actual_tokens=num_decode_tokens,
                max_query_len=1,
                max_seq_len=attn_metadata.max_seq_len,
                is_prefill=False,
            )
            attn_out[:num_decode_tokens] = self._decode_attention(
                q[:num_decode_tokens], kv_cache, decode_meta, Pi, centroids, PiT, layer
            )

            # --- Prefill portion (remaining requests) ---
            # CRITICAL: use prefill-specific max_seq_len so flash_attn's
            # fast path (max_query_len == max_seq_len) triggers for
            # first-chunk prefills. Using full-batch max_seq_len breaks
            # this because decode requests inflate max_seq_len.
            prefill_seq_lens = attn_metadata.seq_lens[num_decodes:]
            # Use the CPU-resident `seq_lens` upper-bound from the metadata
            # (populated in the builder) to compute the prefill sub-batch
            # max without a GPU→CPU sync.
            if attn_metadata.seq_lens_cpu is not None:
                prefill_max_seq = int(attn_metadata.seq_lens_cpu[num_decodes:].max())
            else:
                prefill_max_seq = attn_metadata.max_seq_len
            prefill_qsl = (
                attn_metadata.query_start_loc[num_decodes:] - num_decode_tokens
            )
            prefill_qsl_cpu = None
            if attn_metadata.query_start_loc_cpu is not None:
                prefill_qsl_cpu = (
                    attn_metadata.query_start_loc_cpu[num_decodes:] - num_decode_tokens
                )
            prefill_meta = TurboQuantMetadata(
                seq_lens=prefill_seq_lens,
                slot_mapping=attn_metadata.slot_mapping[num_decode_tokens:N],
                block_table=attn_metadata.block_table[num_decodes:],
                query_start_loc=prefill_qsl,
                num_actual_tokens=N - num_decode_tokens,
                max_query_len=attn_metadata.max_query_len,
                max_seq_len=prefill_max_seq,
                is_prefill=True,
                query_start_loc_cpu=prefill_qsl_cpu,
                seq_lens_cpu=attn_metadata.seq_lens_cpu[num_decodes:]
                if attn_metadata.seq_lens_cpu is not None
                else None,
            )
            k = key[:N].view(N, self.num_kv_heads, self.head_size)
            v = value[:N].view(N, self.num_kv_heads, self.head_size)
            attn_out[num_decode_tokens:] = self._prefill_attention(
                q[num_decode_tokens:],
                k[num_decode_tokens:],
                v[num_decode_tokens:],
                kv_cache,
                prefill_meta,
                Pi,
                centroids,
                PiT,
                layer=layer,
            )

        # Write into output buffer: attn_out is (N, Hq, D)
        # output may be 2D (N, Hq*D) or 3D (N, Hq, D)
        if output.ndim == 3:
            output[:N] = attn_out.to(output.dtype)
        else:
            output[:N] = attn_out.reshape(N, -1).to(output.dtype)
        return output

    # ------------------------------------------------------------------ #
    #  Store K/V into combined cache (vectorized)                         #
    # ------------------------------------------------------------------ #
    def _store_kv(
        self,
        key: torch.Tensor,  # (N, Hk, D)
        value: torch.Tensor,  # (N, Hk, D)
        kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size)
        slot_mapping: torch.Tensor,
        layer: Any,
    ):
        """Quantize + store via fused Triton kernel."""
        if self._soa_store:
            # SoA layout (data region + metadata region separated per block),
            # required by the FlyDSL decode kernel. Pure-Triton store; the
            # cache tensor shape is identical to the default AoS store, only
            # the within-block byte convention differs.
            soa_store, _, _ = _soa_imports()
            soa_store(
                key=key,
                value=value,
                kv_cache=kv_cache,
                slot_mapping=slot_mapping,
                PiT=layer._tq_PiT,
                midpoints=layer._tq_midpoints,
                mse_bits=self.tq_config.key_mse_bits,
                key_packed_size=self.tq_config.key_packed_size,
                value_quant_bits=self.tq_config.effective_value_quant_bits,
                key_fp8=self.tq_config.key_fp8,
                centroids=layer._tq_centroids,
                norm_correction=self.tq_config.norm_correction,
            )
            return
        triton_turboquant_store(
            key,
            value,
            kv_cache,
            slot_mapping,
            layer._tq_PiT,
            layer._tq_midpoints,
            mse_bits=self.tq_config.key_mse_bits,
            key_packed_size=self.tq_config.key_packed_size,
            value_quant_bits=self.tq_config.effective_value_quant_bits,
            key_fp8=self.tq_config.key_fp8,
        )

    # ------------------------------------------------------------------ #
    #  Prefill: SDPA on raw Q/K/V with causal mask                        #
    # ------------------------------------------------------------------ #
    def _prefill_attention(
        self,
        query: torch.Tensor,  # (N, Hq, D)
        key: torch.Tensor,  # (N, Hk, D)
        value: torch.Tensor,  # (N, Hk, D)
        kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size)
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: Any = None,
    ) -> torch.Tensor:
        N, Hq, D = query.shape

        # Fast path: use flash_attn for first-chunk prefills (all K/V in batch).
        # max_query_len == max_seq_len means no request has prior cached KV.
        # Both are Python ints — no GPU sync.
        if _HAS_FLASH_ATTN and attn_metadata.max_query_len == attn_metadata.max_seq_len:
            return self._flash_attn_varlen(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=attn_metadata.query_start_loc,
                cu_seqlens_k=attn_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.max_query_len,
                max_seqlen_k=attn_metadata.max_query_len,
            )

        # Continuation or no flash_attn: per-request attention.
        # For continuation chunks (seq_len > q_len), we must attend to
        # previously cached K/V from the TQ cache, not just the current
        # chunk's raw K/V.
        Hk = key.shape[1]
        use_gqa = Hk < Hq
        query_start_loc = attn_metadata.query_start_loc
        num_reqs = query_start_loc.shape[0] - 1

        output = torch.zeros(N, Hq, D, device=query.device, dtype=query.dtype)

        # Prefer the CPU-resident copies from the metadata if populated —
        # otherwise `.tolist()` on GPU tensors forces a synchronizing copy.
        if attn_metadata.query_start_loc_cpu is not None:
            qsl = attn_metadata.query_start_loc_cpu.tolist()
        else:
            qsl = query_start_loc.tolist()
        if attn_metadata.seq_lens_cpu is not None:
            seq_lens_list = attn_metadata.seq_lens_cpu.tolist()
        else:
            seq_lens_list = attn_metadata.seq_lens.tolist()

        # Pre-allocate cu_seqlens for single-request flash_attn calls
        # to avoid per-request host→device tensor creation.
        if not hasattr(self, "_cu_2"):
            self._cu_2 = torch.zeros(2, device=query.device, dtype=torch.int32)
        # Cache arange on self (avoid per-call kernel launch).
        _max_seq = attn_metadata.max_seq_len
        _ac: torch.Tensor | None = getattr(self, "_arange_cache", None)
        if _ac is None or _ac.shape[0] <= _max_seq:
            _ac = torch.arange(
                0, _max_seq + 1, device=query.device, dtype=attn_metadata.seq_lens.dtype
            )
            self._arange_cache = _ac
        _arange_cache: torch.Tensor = _ac

        for i in range(num_reqs):
            q_start = qsl[i]
            q_end = qsl[i + 1]
            q_len = q_end - q_start
            if q_len <= 0:
                continue

            seq_len = seq_lens_list[i]
            q_seq = query[q_start:q_end]  # (q_len, Hq, D)
            k_seq = key[q_start:q_end]  # (q_len, Hk, D)
            v_seq = value[q_start:q_end]  # (q_len, Hk, D)

            if q_len == seq_len:
                # First-chunk prefill: all K/V are in the current batch.
                if _HAS_FLASH_ATTN:
                    # Assign to slice to avoid gpu/cpu sync.
                    self._cu_2[1:2] = q_len
                    cu = self._cu_2
                    out = self._flash_attn_varlen(
                        q=q_seq,
                        k=k_seq,
                        v=v_seq,
                        cu_seqlens_q=cu,
                        cu_seqlens_k=cu,
                        max_seqlen_q=q_len,
                        max_seqlen_k=q_len,
                    )
                else:
                    q_t = q_seq.transpose(0, 1).contiguous()
                    k_t = k_seq.transpose(0, 1).contiguous()
                    v_t = v_seq.transpose(0, 1).contiguous()
                    out = F.scaled_dot_product_attention(
                        q_t,
                        k_t,
                        v_t,
                        is_causal=True,
                        scale=self.scale,
                        enable_gqa=use_gqa,
                    ).transpose(0, 1)
                output[q_start:q_end] = out.to(query.dtype)
            else:
                # Continuation chunk: tokens already stored to TQ cache
                # by do_kv_cache_update. Use decode kernel directly to
                # avoid O(cached_len) full-dequant per continuation.
                # For large continuations, fall back to _continuation_prefill.
                cached_len = seq_len - q_len
                if q_len <= _CONTINUATION_DECODE_THRESHOLD:
                    # Fast path: treat each query as a decode request
                    # with incremental seq_lens for causal masking.
                    # Slice from pre-built arange (no kernel launch)
                    synth_seq_lens = _arange_cache[cached_len + 1 : seq_len + 1]
                    synth_bt = attn_metadata.block_table[i : i + 1].expand(q_len, -1)
                    if self._soa_store:
                        # The cache was written in SoA layout (always, for FlyDSL),
                        # so it MUST be read with the SoA-aware decode. The
                        # default AoS decode reads k_norm/v_scale/v_zero from
                        # the wrong offsets in a SoA cache -> garbage
                        # cached-prefix output ->
                        # accuracy collapse on every multi-turn / prefix-cached
                        # (APC) request. Continuation stays on the Triton SoA
                        # path even when FlyDSL is the main decode kernel
                        # (FlyDSL is decode-batch only).
                        out = self._dispatch_decode_soa(
                            query=q_seq,
                            kv_cache=kv_cache,
                            block_table=synth_bt,
                            seq_lens=synth_seq_lens,
                            Pi=Pi,
                            centroids=centroids,
                            scale=self.scale,
                            mse_bits=self.tq_config.key_mse_bits,
                            key_packed_size=self.tq_config.key_packed_size,
                            value_quant_bits=(
                                self.tq_config.effective_value_quant_bits
                            ),
                            value_packed_size=self.tq_config.value_packed_size,
                            max_seq_len=int(seq_len),
                            key_fp8=self.tq_config.key_fp8,
                            norm_correction=self.tq_config.norm_correction,
                            PiT=PiT,
                            sinks=self.sinks,
                            sliding_window=self.sliding_window,
                        )
                    else:
                        out = triton_turboquant_decode_attention(
                            query=q_seq,
                            kv_cache=kv_cache,
                            block_table=synth_bt,
                            seq_lens=synth_seq_lens,
                            Pi=Pi,
                            centroids=centroids,
                            scale=self.scale,
                            mse_bits=self.tq_config.key_mse_bits,
                            key_packed_size=self.tq_config.key_packed_size,
                            value_quant_bits=(
                                self.tq_config.effective_value_quant_bits
                            ),
                            key_fp8=self.tq_config.key_fp8,
                            norm_correction=self.tq_config.norm_correction,
                            PiT=PiT,
                            pi_is_hadamard=True,
                        )
                else:
                    # Large continuation: dequant cached K/V and use
                    # flash_attn for better throughput.
                    out = self._continuation_prefill(
                        layer,
                        q_seq,
                        k_seq,
                        v_seq,
                        kv_cache,
                        attn_metadata.block_table[i : i + 1],
                        cached_len,
                        seq_len,
                        Pi,
                        centroids,
                    )
                output[q_start:q_end] = out.to(query.dtype)

        return output

    def _dequant_context(
        self,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        centroids: torch.Tensor,
        k_out: torch.Tensor,  # (1, Hk, >= n_pos, D) float16
        v_out: torch.Tensor,
        n_pos: int,
        pos_offset: int = 0,
    ) -> None:
        """Dequantize `[pos_offset, pos_offset + n_pos)` of the cached context.

        Written from row 0 of the destination whatever `pos_offset` is, so the
        buffers are sized by the slab rather than by the context.
        """
        D = k_out.shape[3]
        Hk = k_out.shape[1]
        device = k_out.device
        block_size = kv_cache.shape[1]
        BLOCK_D = triton.next_power_of_2(D)
        mse_bytes = self._mse_bytes
        val_data_bytes = self._val_data_bytes

        grid = (n_pos, Hk)
        if self._soa_store:
            # SoA-aware dequant: read the data/metadata-separated SoA cache
            # written by the SoA store. Constants must match the store side.
            _, soa_dequant, _ = _soa_imports()
            key_fp8 = self.tq_config.key_fp8
            key_data_bytes = D if key_fp8 else mse_bytes
            data_bytes_per_slot = key_data_bytes + val_data_bytes
            meta_region_offset = block_size * Hk * data_bytes_per_slot
            num_soa_fields = 2 if key_fp8 else 3
            soa_k_norm = 0
            soa_v_scale = 0 if key_fp8 else 1
            soa_v_zero = 1 if key_fp8 else 2
            kv_cache_u16 = kv_cache.view(torch.uint16)
            soa_dequant[grid](
                kv_cache,
                kv_cache_u16,
                block_table,
                centroids,
                k_out,
                v_out,
                k_out.stride(0),
                k_out.stride(1),
                k_out.stride(2),
                v_out.stride(0),
                v_out.stride(1),
                v_out.stride(2),
                kv_cache.stride(0),
                block_table.stride(0),
                HEAD_DIM=D,
                BLOCK_SIZE=block_size,
                NUM_KV_HEADS=Hk,
                MSE_BYTES=mse_bytes,
                VQB=self.tq_config.effective_value_quant_bits,
                VAL_DATA_BYTES=val_data_bytes,
                MSE_BITS=self.tq_config.key_mse_bits,
                KEY_FP8=1 if key_fp8 else 0,
                KEY_DATA_BYTES=key_data_bytes,
                META_REGION_OFFSET=meta_region_offset,
                NUM_SOA_FIELDS=num_soa_fields,
                SOA_K_NORM=soa_k_norm,
                SOA_V_SCALE=soa_v_scale,
                SOA_V_ZERO=soa_v_zero,
                BLOCK_D=BLOCK_D,
                NORM_CORRECTION=1 if self.tq_config.norm_correction else 0,
                FP8_E4B15=_use_fp8_e4b15(device.index or 0),
                POS_OFFSET=pos_offset,
                num_warps=4,
            )
        else:
            _tq_full_dequant_kv[grid](
                kv_cache,
                block_table,
                centroids,
                k_out,
                v_out,
                k_out.stride(0),
                k_out.stride(1),
                k_out.stride(2),
                v_out.stride(0),
                v_out.stride(1),
                v_out.stride(2),
                kv_cache.stride(0),
                kv_cache.stride(1),
                kv_cache.stride(2),
                block_table.stride(0),
                HEAD_DIM=D,
                BLOCK_SIZE=block_size,
                NUM_KV_HEADS=Hk,
                MSE_BYTES=mse_bytes,
                KPS=self.tq_config.key_packed_size,
                VQB=self.tq_config.effective_value_quant_bits,
                VAL_DATA_BYTES=val_data_bytes,
                MSE_BITS=self.tq_config.key_mse_bits,
                KEY_FP8=1 if self.tq_config.key_fp8 else 0,
                BLOCK_D=BLOCK_D,
                NORM_CORRECTION=1 if self.tq_config.norm_correction else 0,
                FP8_E4B15=_use_fp8_e4b15(device.index or 0),
                POS_OFFSET=pos_offset,
                num_warps=4,
            )

    def _prefill_slab_tokens(self, Hk: int, D: int, block_size: int, qdtype) -> int:
        """Context positions per dequant slab, or 0 to do it in one piece.

        Derived from the configured byte budget rather than set directly: the
        slab buffers are `num_kv_heads` x `head_size` wide and there are four
        or five of them, so a token figure would make the operator do that
        arithmetic. Rounded down to a
        whole number of KV blocks, and at least one block -- a budget too small
        for a single block is honoured as "no chunking" rather than silently
        producing a degenerate slab.

        The monolithic path is the only one available without flash-attention,
        whose log-sum-exp output the merge needs.
        """
        if not self._prefill_workspace_bytes or not _HAS_FLASH_ATTN:
            return 0
        per_token = Hk * D * (
            2 * 2  # k/v dequant targets, always fp16
            + (2 if not self.tq_config.key_fp8 else 0)  # rotated keys
            + 2 * qdtype.itemsize  # k/v laid out for flash-attention
        )
        slab = (self._prefill_workspace_bytes // per_token // block_size) * block_size
        return slab if slab >= block_size else 0

    def _continuation_prefill(
        self,
        layer: Any,
        query: torch.Tensor,
        key_chunk: torch.Tensor,
        val_chunk: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        cached_len: int,
        seq_len: int,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
    ) -> torch.Tensor:
        """Attend a continuation chunk to everything already cached."""
        slab = self._prefill_slab_tokens(
            key_chunk.shape[1], query.shape[2], kv_cache.shape[1], query.dtype
        )
        args = (
            layer, query, key_chunk, val_chunk, kv_cache, block_table,
            cached_len, seq_len, Pi, centroids,
        )
        if slab and cached_len > slab:
            return self._continuation_prefill_chunked(*args, slab=slab)
        return self._continuation_prefill_monolithic(*args)

    def _continuation_prefill_monolithic(
        self,
        layer: Any,
        query: torch.Tensor,  # (q_len, Hq, D)
        key_chunk: torch.Tensor,  # (q_len, Hk, D)
        val_chunk: torch.Tensor,  # (q_len, Hk, D)
        kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size)
        block_table: torch.Tensor,  # (1, max_num_blocks)
        cached_len: int,
        seq_len: int,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
    ) -> torch.Tensor:
        """Handle continuation chunk by dequanting cached K/V from TQ cache.

        Dequants previously cached K/V, concatenates with the current
        chunk's raw K/V, then runs flash_attn with causal masking.
        """
        q_len, Hq, D = query.shape
        Hk = key_chunk.shape[1]
        device = query.device
        block_size = kv_cache.shape[1]
        BLOCK_D = triton.next_power_of_2(D)

        mse_bytes = self._mse_bytes
        val_data_bytes = self._val_data_bytes

        # Dequant cached K/V from TQ cache
        # Allocate slightly over to align to block_size for the grid.
        # Reuse cached buffers to avoid per-call allocation (~16MB at 8K).
        alloc_len = math.ceil(cached_len / block_size) * block_size
        buf_shape = (1, Hk, alloc_len, D)
        # Use WorkspaceManager for dequant buffers.
        # Shared across all layers — saves 60× memory at long context.
        # Required for CUDA Graph capture (per-layer growth incompatible with CG).
        k_buf, v_buf = current_workspace_manager().get_simultaneous(
            (buf_shape, torch.float16),
            (buf_shape, torch.float16),
        )
        # Skip .zero_() — kernel writes all positions up to cached_len,
        # and we only read [:cached_len] afterwards.
        k_cached = k_buf[:, :, :alloc_len, :]
        v_cached = v_buf[:, :, :alloc_len, :]

        self._dequant_context(
            kv_cache, block_table, centroids, k_cached, v_cached, alloc_len
        )
        # Inverse-rotate MSE keys back to original space
        if not self.tq_config.key_fp8:
            # fp16 matmul for rotation (2× less bandwidth, uses fp16 tensor cores)
            Pi_half = layer._tq_Pi_half
            k_flat = k_cached[0, :, :cached_len, :].reshape(-1, D)
            k_flat = k_flat @ Pi_half
            k_cached_trim = k_flat.reshape(Hk, cached_len, D).transpose(
                0, 1
            )  # (cached_len, Hk, D) — already fp16
        else:
            k_cached_trim = k_cached[0, :, :cached_len, :].transpose(
                0, 1
            )  # (cached_len, Hk, D)

        # Skip .contiguous() — the copy into k_full/v_full handles layout
        v_cached_trim = v_cached[0, :, :cached_len, :].transpose(0, 1)

        # Concatenate cached + current chunk K/V (match query dtype)
        # Pre-allocate full K/V buffer, copy into slices (no cat alloc)
        qdtype = query.dtype
        k_full = torch.empty(seq_len, Hk, D, dtype=qdtype, device=device)
        v_full = torch.empty(seq_len, Hk, D, dtype=qdtype, device=device)
        # copy_ converts dtype inside the copy. `.to(qdtype)` would not: the
        # rotation above emits fp16 while qdtype follows the query (bf16 on
        # most models), so the out-of-place conversion materializes a second
        # full-context tensor before the assignment reads it. Measured on
        # Qwen3.8-27B at a 117K prompt, that temporary was 229 MiB -- a quarter
        # of the whole prefill peak -- for a value discarded one line later.
        k_full[:cached_len].copy_(k_cached_trim)
        k_full[cached_len:] = key_chunk
        v_full[:cached_len].copy_(v_cached_trim)
        v_full[cached_len:] = val_chunk

        # Attention: q_len queries attending to seq_len K/V with causal mask
        if _HAS_FLASH_ATTN:
            # Reuse pre-allocated cu_seqlens (avoid host→device transfer)
            if not hasattr(self, "_cu_2_q"):
                self._cu_2_q = torch.zeros(2, device=device, dtype=torch.int32)
                self._cu_2_k = torch.zeros(2, device=device, dtype=torch.int32)
            # Assigning to slice uses fill_ which avoids cpu/gpu sync.
            self._cu_2_q[1:2] = q_len
            self._cu_2_k[1:2] = seq_len
            cu_seqlens_q = self._cu_2_q
            cu_seqlens_k = self._cu_2_k
            return self._flash_attn_varlen(
                q=query,
                k=k_full,
                v=v_full,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=q_len,
                max_seqlen_k=seq_len,
            )
        else:
            # SDPA fallback: expand KV for GQA, build causal mask
            q_t = query.transpose(0, 1).unsqueeze(0)  # (1, Hq, q_len, D)
            k_t = k_full.transpose(0, 1).unsqueeze(0)  # (1, Hk, seq_len, D)
            v_t = v_full.transpose(0, 1).unsqueeze(0)  # (1, Hk, seq_len, D)
            # Build causal mask: query position p can attend to K position j
            # where j <= cached_len + p (p is 0-indexed within chunk)
            q_pos = torch.arange(q_len, device=device).unsqueeze(1) + cached_len
            k_pos = torch.arange(seq_len, device=device).unsqueeze(0)
            mask = k_pos <= q_pos  # (q_len, seq_len)
            out = F.scaled_dot_product_attention(
                q_t,
                k_t,
                v_t,
                attn_mask=mask,
                scale=self.scale,
                enable_gqa=(Hk < Hq),
            )  # (1, Hq, q_len, D)
            return out[0].transpose(0, 1)  # (q_len, Hq, D)

    def _continuation_prefill_chunked(
        self,
        layer: Any,
        query: torch.Tensor,  # (q_len, Hq, D)
        key_chunk: torch.Tensor,  # (q_len, Hk, D)
        val_chunk: torch.Tensor,  # (q_len, Hk, D)
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        cached_len: int,
        seq_len: int,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        slab: int = 0,
    ) -> torch.Tensor:
        """Same attention as the monolithic path, in slabs of the cached context.

        Every query attends to *all* of the cached prefix -- the causal mask
        only starts biting inside the current chunk -- so the prefix can be cut
        anywhere and its partial attentions merged by log-sum-exp, and the
        chunk is plain causal self-attention against its own K/V. Nothing here
        is ever sized by `cached_len`: the buffers are the slab, the partials
        are the chunk.

        See tests/kernels/turboquant/test_continuation_prefill_split.py, which
        pins that decomposition against fp32 SDPA under the explicit mask.
        """
        q_len, Hq, D = query.shape
        Hk = key_chunk.shape[1]
        device = query.device
        qdtype = query.dtype
        rotate = not self.tq_config.key_fp8

        cu_q = torch.tensor([0, q_len], device=device, dtype=torch.int32)

        # One request covering the largest slab; later slabs reuse the views.
        shapes = [
            (((1, Hk, slab, D)), torch.float16),  # K dequant target
            (((1, Hk, slab, D)), torch.float16),  # V dequant target
            (((slab, Hk, D)), qdtype),  # K for flash-attention
            (((slab, Hk, D)), qdtype),  # V for flash-attention
        ]
        # The merge's fp32 partials, reserved beside the slab (see
        # _reserve_workspace): the running output, merged into in place, and
        # one partial widened to fp32 to match it.
        shapes.append((((q_len, Hq, D)), torch.float32))
        shapes.append((((q_len, Hq, D)), torch.float32))
        if rotate:
            # The rotation is a matmul, so it cannot write over its own input.
            shapes.append((((Hk * slab, D)), torch.float16))
        bufs = current_workspace_manager().get_simultaneous(*shapes)
        k_dq, v_dq, k_fa, v_fa, acc_o, part_o = bufs[:6]
        k_rot = bufs[6] if rotate else None

        acc_lse: torch.Tensor | None = None

        for start in range(0, cached_len, slab):
            n = min(slab, cached_len - start)
            self._dequant_context(
                kv_cache, block_table, centroids, k_dq, v_dq, n, start
            )

            if rotate:
                # Rotate the whole slab even when the last one is short: the
                # matmul is row-independent, and slicing k_dq first would make
                # the reshape non-contiguous and copy.
                Pi_half = layer._tq_Pi_half
                torch.mm(k_dq[0].reshape(-1, D), Pi_half, out=k_rot)
                k_src = k_rot.reshape(Hk, slab, D)[:, :n, :]
            else:
                k_src = k_dq[0, :, :n, :]
            # copy_ converts dtype inside the copy; `.to()` here would
            # materialize a second slab. See the note in the monolithic path.
            k_fa[:n].copy_(k_src.transpose(0, 1))
            v_fa[:n].copy_(v_dq[0, :, :n, :].transpose(0, 1))

            o_i, lse_i = self._flash_attn_varlen(
                q=query,
                k=k_fa[:n],
                v=v_fa[:n],
                cu_seqlens_q=cu_q,
                cu_seqlens_k=torch.tensor([0, n], device=device, dtype=torch.int32),
                max_seqlen_q=q_len,
                max_seqlen_k=n,
                causal=False,
                return_softmax_lse=True,
            )
            if acc_lse is None:
                acc_o.copy_(o_i)
                acc_lse = lse_i
            else:
                # fp32 throughout: each merge rounds to the accumulator's
                # dtype, so a bf16 one would compound once per slab. The
                # output merges in place -- each thread of the kernel reads
                # and writes only its own pack -- but the LSE must not: one
                # thread per head writes it while the others still read it.
                part_o.copy_(o_i)
                merged_lse = torch.empty_like(acc_lse)
                merge_attn_states(
                    acc_o, acc_o, acc_lse, part_o, lse_i,
                    output_lse=merged_lse,
                )
                acc_lse = merged_lse

        suffix_o, suffix_lse = self._flash_attn_varlen(
            q=query,
            k=key_chunk,
            v=val_chunk,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_q,
            max_seqlen_q=q_len,
            max_seqlen_k=q_len,
            causal=True,
            return_softmax_lse=True,
        )
        # merge_attn_states requires one dtype across output and inputs, so the
        # final merge lands in fp32, in place, and is cast once.
        part_o.copy_(suffix_o)
        merge_attn_states(acc_o, acc_o, acc_lse, part_o, suffix_lse)
        return acc_o.to(qdtype)

    # ------------------------------------------------------------------ #
    #  Decode: Triton TQ decode attention                                 #
    # ------------------------------------------------------------------ #
    def _decode_attention(
        self,
        query: torch.Tensor,  # (B, Hq, D)
        kv_cache: torch.Tensor,  # (num_blocks, block_size, Hk, slot_size)
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        # Acquire shared decode scratch buffers from WorkspaceManager.
        # Layers execute sequentially so one set of buffers is sufficient.
        # Falls back to kernel-internal allocation if workspace unavailable.
        B = query.shape[0]
        D = self.head_size
        S = _decode_kv_splits(B, self.max_num_kv_splits, self._split_factors)
        Hq = self.num_heads
        mid_o_buf = output_buf = lse_buf = None
        if is_workspace_manager_initialized():
            # output_buf in query dtype — matches the in-kernel fp16 cast in stage2.
            mid_o_buf, output_buf, lse_buf = (
                current_workspace_manager().get_simultaneous(
                    ((B, Hq, S, D + 1), torch.float32),
                    ((B, Hq, D), query.dtype),
                    ((B, Hq), torch.float32),
                )
            )

        if self._use_flydsl:
            # FlyDSL decode (gfx950, MSE-key, HEAD_SIZE=128, GQA in {6, 8, 16}).
            # GQA-6 routes to the MiniMax sibling kernel. Ineligible layers fall
            # back to SoA Triton decode.
            _gqa = self.num_kv_groups
            flydsl_gqa_ok = (_gqa in (8, 16)) or (
                _gqa == 6 and is_flydsl_gqa6_available()
            )
            flydsl_eligible = (
                not self.tq_config.key_fp8
                and self.tq_config.key_mse_bits == 4
                and self.tq_config.effective_value_quant_bits == 4
                and self.head_size == 128
                and flydsl_gqa_ok
                and kv_cache.shape[1] in (16, 32)
                and self.sinks is None
                and not (self.sliding_window and self.sliding_window > 0)
            )
            if flydsl_eligible:
                return flydsl_turboquant_decode_attention(
                    query=query,
                    kv_cache=kv_cache,
                    block_table=attn_metadata.block_table,
                    seq_lens=attn_metadata.seq_lens,
                    Pi=Pi,
                    centroids=centroids,
                    scale=self.scale,
                    mse_bits=self.tq_config.key_mse_bits,
                    key_packed_size=self.tq_config.key_packed_size,
                    value_quant_bits=self.tq_config.effective_value_quant_bits,
                    value_packed_size=self.tq_config.value_packed_size,
                    max_seq_len=attn_metadata.max_seq_len,
                    key_fp8=self.tq_config.key_fp8,
                    norm_correction=self.tq_config.norm_correction,
                    PiT=PiT,
                    mid_o_buf=mid_o_buf,
                    output_buf=output_buf,
                    lse_buf=lse_buf,
                    buf_holder=layer,
                    max_num_kv_splits=self.max_num_kv_splits,
                    sinks=self.sinks,
                )
            logger.warning_once(
                "TurboQuant FlyDSL ineligible (key_fp8=%s mse_bits=%s vqb=%s "
                "head_size=%s num_kv_groups=%s sinks=%s) -> SoA Triton decode",
                self.tq_config.key_fp8,
                self.tq_config.key_mse_bits,
                self.tq_config.effective_value_quant_bits,
                self.head_size,
                self.num_kv_groups,
                self.sinks is not None,
            )
            return self._dispatch_decode_soa(
                query=query,
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table,
                seq_lens=attn_metadata.seq_lens,
                Pi=Pi,
                centroids=centroids,
                scale=self.scale,
                mse_bits=self.tq_config.key_mse_bits,
                key_packed_size=self.tq_config.key_packed_size,
                value_quant_bits=self.tq_config.effective_value_quant_bits,
                value_packed_size=self.tq_config.value_packed_size,
                max_seq_len=attn_metadata.max_seq_len,
                key_fp8=self.tq_config.key_fp8,
                norm_correction=self.tq_config.norm_correction,
                PiT=PiT,
                mid_o_buf=mid_o_buf,
                output_buf=output_buf,
                lse_buf=lse_buf,
                buf_holder=layer,
                max_num_kv_splits=self.max_num_kv_splits,
                sinks=self.sinks,
                sliding_window=self.sliding_window,
            )

        result = triton_turboquant_decode_attention(
            query=query,
            kv_cache=kv_cache,
            block_table=attn_metadata.block_table,
            seq_lens=attn_metadata.seq_lens,
            Pi=Pi,
            centroids=centroids,
            scale=self.scale,
            mse_bits=self.tq_config.key_mse_bits,
            key_packed_size=self.tq_config.key_packed_size,
            value_quant_bits=self.tq_config.effective_value_quant_bits,
            key_fp8=self.tq_config.key_fp8,
            norm_correction=self.tq_config.norm_correction,
            PiT=PiT,
            mid_o_buf=mid_o_buf,
            output_buf=output_buf,
            lse_buf=lse_buf,
            buf_holder=layer,
            max_num_kv_splits=S,
            pi_is_hadamard=True,
        )
        return result

    def _dispatch_decode_soa(self, **kwargs):
        """SoA-aware Triton decode — fallback for FlyDSL-ineligible layers.

        The SoA decode launcher accepts a subset of the FlyDSL kwargs; filter to
        the params it accepts and raise if a *meaningful* (non-None) kwarg would
        be silently dropped (so we never mask a real feature gap).
        """
        import inspect

        _, _, soa_decode = _soa_imports()
        accepted = set(inspect.signature(soa_decode).parameters)
        dropped = [k for k, v in kwargs.items() if k not in accepted and v is not None]
        if dropped:
            raise NotImplementedError(
                f"SoA decode does not support kwargs {sorted(dropped)}"
            )
        return soa_decode(**{k: v for k, v in kwargs.items() if k in accepted})
