"""The first half of a LoRA layer (x times A) for a decode batch, spread over the card.

SGLang's kernel (sglang/kernels/ops/gemm/chunked_sgmv_shrink.py, Apache-2.0, the pattern of this one) gives one adapter's 16 tokens to ONE program,
which reads the 4,096 / 12,288 wide side piece by piece.  Here every piece is a program of its own and the pieces are added up in float32.  Same
sums, same adapters, only the order of the additions differs."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["num_segs"])
def _shrink_pieces(x, weights, total, seg_indptr, weight_indices, lora_ranks, permutation, num_segs,
                   N: tl.constexpr, K: tl.constexpr, NUM_SLICES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_s = tl.program_id(2)
    if pid_s >= num_segs:
        return
    start, end = tl.load(seg_indptr + pid_s), tl.load(seg_indptr + pid_s + 1)
    if start == end:
        return
    w = tl.load(weight_indices + pid_s)
    rank = tl.load(lora_ranks + w)
    if rank == 0:
        return
    s = tl.arange(0, BLOCK_M) + start
    row = tl.load(permutation + s, mask=s < end, other=0)
    n = tl.arange(0, BLOCK_N) + tl.program_id(0) * BLOCK_N
    k = tl.arange(0, BLOCK_K) + tl.program_id(1) * BLOCK_K
    n_ok = n < tl.minimum(N, rank * NUM_SLICES)
    a = tl.load(x + row[:, None] * K + k[None, :], mask=(s[:, None] < end) & (k[None, :] < K), other=0.0)
    b = tl.load(weights + w * (N * K) + k[:, None] + n[None, :] * K, mask=(k[:, None] < K) & n_ok[None, :], other=0.0)
    part = tl.dot(a, b, out_dtype=tl.float32)
    tl.atomic_add(total + row[:, None] * N + n[None, :], part, mask=(s[:, None] < end) & n_ok[None, :], sem="relaxed")


def shrink_split(x, weights, batch_info, num_slices, block_k=512):
    S, (_, N, K) = x.shape[0], weights.shape
    segs = batch_info.weight_indices.shape[0] if batch_info.use_cuda_graph else batch_info.num_segments
    total = torch.zeros((S, N), device=x.device, dtype=torch.float32)
    _shrink_pieces[(triton.cdiv(N, 32), triton.cdiv(K, block_k), segs)](
        x, weights, total, batch_info.seg_indptr, batch_info.weight_indices, batch_info.lora_ranks, batch_info.permutation, segs,
        N=N, K=K, NUM_SLICES=num_slices, BLOCK_M=batch_info.max_len, BLOCK_N=32, BLOCK_K=block_k, num_warps=4)
    return total.to(x.dtype)


def shrink(original, x, weights, batch_info, num_slices):
    """Small batches (decoding: one token per request) in pieces, prefill as SGLang does it."""
    if x.shape[0] <= 128 and batch_info.max_len == 16 and weights.shape[2] >= 1024:
        return shrink_split(x, weights, batch_info, num_slices)
    return original(x=x, weights=weights, batch_info=batch_info, num_slices=num_slices)
