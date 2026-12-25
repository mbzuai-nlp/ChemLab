"""SGLang plugin (SGLang's own plugin interface, nothing in the installed package is changed): faster decoding for batches with pictures and a LoRA
adapter, same results.  serve_policy.sh puts this folder on PYTHONPATH; RUA_SGLANG_SPEED=0 switches all of it off.  Measured 12-22, SGLang 0.5.20.

1. No wait for the GPU in every step.  ForwardBatch builds the picture offsets of the running requests with a copy from pageable memory (one per step,
   three with a draft head); such a copy waits until the GPU has finished what it was given before, which undoes the overlap scheduler for every
   batch with pictures (6.7 of 21.8 ms per step).  Here the same numbers go over from pinned memory.
2. The first half of every LoRA layer spread over the card: rua_sglang_lora.py.
3. Pictures are cut into patches on the processor (12-22 ms each), not on the card that is busy writing: there every small step of it waited for its
   turn on the card, and since it runs in the server's one main process, finished replies and new requests waited with it (up to 10 s with 16 conversations).
   The trainer does it on the processor too.  RUA_SGLANG_PICTURES=card = SGLang's own way.
4. The recurrent state is remembered where the next turn begins.  A prompt can only be continued from a place whose recurrent state was kept, and SGLang
   keeps one per prompt: the last one, behind the pictures.  Our pictures are the present turn's and stand at the end, so the next turn never gets that
   far: it fell back to the state of the turn before last.  Here the state just before the first picture is kept (SGLang's own way for a branching point,
   only the place is said).  A long shared beginning that has no state yet (the system text, at the start) still comes first.  RUA_SGLANG_STATE=last = as SGLang does it.
"""
import os

FB = "sglang.srt.model_executor.forward_batch_info.ForwardBatch."


def offsets(mm_inputs, device):
    """Each request's distance between text position and picture position, [n] int64 on the card; the numbers never change: read once per request."""
    import torch
    out = []
    for m in mm_inputs:
        d = 0 if m is None else m.__dict__.get("_rua_delta")
        if d is None:
            d = m.__dict__["_rua_delta"] = int(m.mrope_position_delta.item())
        out.append(d)
    return torch.tensor(out, dtype=torch.int64, pin_memory=True).to(device, non_blocking=True)


def decode_positions(original, self, model_runner, batch):
    import torch
    mm, n = batch.multimodal_inputs, self.seq_lens_cpu.shape[0]
    if not mm or len(mm) != n or all(m is None for m in mm) or \
            any(m is not None and m.mrope_positions is not None and m.mrope_positions.shape[1] >= self.seq_lens_cpu[i] for i, m in enumerate(mm)):
        return original(self, model_runner, batch)          # text only, or positions given for the reply too: SGLang's own way
    self.mrope_positions = (offsets(mm, model_runner.device) - 1 + self.seq_lens.to(torch.int64)).unsqueeze(0).repeat(3, 1)


def spec_positions(original, self, model_runner, batch, seq_positions=None):
    mm, n = batch.multimodal_inputs, self.seq_lens.shape[0]
    if not mm or len(mm) != n or all(m is None for m in mm):
        return original(self, model_runner, batch, seq_positions=seq_positions)
    at = (batch.spec_info.positions if seq_positions is None else seq_positions).view(n, -1)
    self.mrope_positions = (at + offsets(mm, model_runner.device).unsqueeze(1)).flatten().unsqueeze(0).repeat(3, 1)


def pictures_on_cpu(original, self, processor):
    return "cpu"


# How many tokens in front of the first picture the next turn no longer has.  run3's caption: "head camera:" (16 was enough).  run4's close view says where the camera stands: 65 to 118 tokens
# (2,491 pairs of turns), so the state was kept behind the place where the next turn differs and nearly every turn fell back one turn further.
AHEAD = int(os.environ.get("RUA_SGLANG_AHEAD") or 16)


def state_before_pictures(original, self, req):
    items = getattr(req.multimodal_inputs, "mm_items", None)
    if items:
        from sglang.srt.runtime_context import mamba_cache_chunk_size
        have, grid, seen = len(req.prefix_indices), mamba_cache_chunk_size(), req.mamba_branching_seqlen
        first = min((o[0] for i in items for o in (i.offsets or ())), default=0)
        at = have + (first - AHEAD - have) // grid * grid                      # AHEAD: the words just in front of the pictures ("== CAMERAS NOW ==", the first one's caption) are this turn's only
        if at > have and not (seen is not None and have + 256 < seen < at - 256):
            req.mamba_branching_seqlen = at
    return original(self, req)


UNLOAD_S = float(os.environ.get("RUA_SGLANG_UNLOAD_S", "90"))        # longer than any reply takes


async def wait_for_unload(original, self, lora_id):
    """5. An adapter is taken away when its last request has ended.  SGLang counts an adapter's requests, and one that fails before it reaches the scheduler (a prompt
    with a stray picture mark, answered 500) is never counted off: the next unload waited for ever and held the lock that every load needs (12-22 20:27: run2 stood
    still for 8 minutes).  Here it waits UNLOAD_S at most."""
    import asyncio
    try:
        await asyncio.wait_for(self._counters[lora_id].wait_for_zero(), UNLOAD_S)
    except asyncio.TimeoutError:
        print(f"rua_sglang_speed: adapter {lora_id} still counts requests after {UNLOAD_S:.0f} s: requests that failed; it is taken away", flush=True)
    self._counters.pop(lora_id, None)


def register():
    want = os.environ.get("RUA_SGLANG_SPEED", "1")
    if want == "0":
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register(FB + "_compute_mrope_positions_decode", decode_positions, HookType.AROUND)
    HookRegistry.register(FB + "compute_spec_mrope_positions", spec_positions, HookType.AROUND)
    if os.environ.get("RUA_SGLANG_PICTURES", "cpu") == "cpu":
        HookRegistry.register("sglang.srt.multimodal.processors.base_processor.BaseMultimodalProcessor._fast_image_processor_device", pictures_on_cpu, HookType.AROUND)
    if os.environ.get("RUA_SGLANG_STATE", "pictures") == "pictures":
        HookRegistry.register("sglang.srt.managers.schedule_batch.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend", state_before_pictures, HookType.AROUND)
    HookRegistry.register("sglang.srt.lora.lora_registry.LoRARegistry.wait_for_unload", wait_for_unload, HookType.AROUND)
    if want != "positions":
        from rua_sglang_lora import shrink
        HookRegistry.register("sglang.kernels.ops.gemm.chunked_sgmv_shrink.chunked_sgmv_lora_shrink_forward", shrink, HookType.AROUND)
    print(f"rua_sglang_speed: on ({want})", flush=True)         # before SGLang sets up its logging
