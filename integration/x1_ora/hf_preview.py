"""Single-client Ora episode server. Run with Ora and serving/sglang on PYTHONPATH."""
import argparse
import asyncio
from contextlib import contextmanager
import threading
import hashlib
import logging
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import Qwen3_5ForConditionalGeneration
from serve import Policy, CAMERAS, EMBODIMENT, SglangSession, FastProtocolProcessor
from ora.inference.streaming import StreamingInferenceServer, StreamingServerCfg
from ora.playground.presets import REAL

CONTEXT = 16384


@contextmanager
def continue_prefill(layers, cache):
    """Transformers 5.5.1 normally ignores GDN history on a multi-token prefill.
    Apply the previous convolution and recurrent states to this observation only.
    The model is exclusively held by Backend.lock until the worker finishes.
    """
    originals = []
    try:
        if cache is not None:
            for layer in layers:
                state = cache.layers[layer.layer_idx]
                original = layer.chunk_gated_delta_rule
                originals.append((layer, layer.causal_conv1d_fn, original))

                def convolve(*, x, weight, bias, activation, seq_idx,
                             history=state.conv_states.clone()):
                    if x.size(-1) < weight.size(-1) or activation not in ("silu", "swish"):
                        raise ValueError("Unsupported observation layout")
                    prefix = torch.cat((history[..., 1:], x), dim=-1)
                    return torch.nn.functional.silu(torch.nn.functional.conv1d(
                        prefix, weight[:, None], bias=bias, groups=weight.size(0)))

                def delta(*args, fn=original, previous=state.recurrent_states, **kw):
                    kw["initial_state"] = previous
                    return fn(*args, **kw)

                layer.causal_conv1d_fn, layer.chunk_gated_delta_rule = convolve, delta
        yield
    finally:
        for layer, conv, rule in originals:
            layer.causal_conv1d_fn, layer.chunk_gated_delta_rule = conv, rule


class TransformersEngine:
    """Implement the generate call used by upstream EngineSession on one HF cache."""
    server_args = SimpleNamespace(enable_deterministic_inference=False)

    def __init__(self, backend):
        self.backend = backend
        self.closed = threading.Event()
        self.cache = None

    async def open(self):
        pass

    async def close(self):
        self.closed.set()
        self.cache = None

    async def async_generate(self, **kwargs):
        async with self.backend.lock:
            worker = asyncio.create_task(asyncio.to_thread(self.forward, **kwargs))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                self.closed.set()
                await asyncio.gather(worker, return_exceptions=True)
                raise

    @torch.inference_mode()
    def forward(self, *, input_ids, sampling_params, image_data, session_params,
                custom_logit_processor, video_data, rid):
        model = self.backend.model
        params = sampling_params["custom_params"]
        output = []
        req = SimpleNamespace(output_ids=output)
        params["__req__"] = req
        pos = torch.tensor(session_params["mrope_positions"],dtype=torch.long,device="cuda")
        offset = int(pos.max()) + 1
        ids = torch.tensor(input_ids, dtype=torch.long, device="cuda").reshape(1,-1)
        positions = pos[:,None]
        media = {}
        if image_data:
            media = {k: image_data[0][k].cuda() for k in ("pixel_values","image_grid_thw")}
        reason = "length"
        for i in range(sampling_params["max_new_tokens"]):
            if self.closed.is_set():
                raise RuntimeError("Episode closed")
            with continue_prefill(self.backend.gdn, self.cache if i == 0 else None):
                result = model(input_ids=ids, position_ids=positions, **media, use_cache=True,
                               past_key_values=self.cache, logits_to_keep=1)
            self.cache, media = result.past_key_values, {}
            scores = custom_logit_processor(result.logits[:, -1].float().clone(), [params])
            token = int(torch.multinomial(scores.softmax(-1), 1).item())
            output.append(token)
            if token in sampling_params["stop_token_ids"]:
                reason = "stop"
                break
            ids = torch.tensor([[token]], device="cuda")
            positions = torch.full((3,1,1),offset+i,device="cuda",dtype=torch.long)
        if params.get("force") is None and output[0] in self.backend.policy.protocol.action_schedule[0]:
            self.cache.crop(-1-session_params["evict_attention_to"])
        return dict(output_ids=output, meta_info=dict(finish_reason=dict(type=reason),
                    prompt_tokens=len(input_ids), completion_tokens=len(output)))


class Session(SglangSession):
    """Keep upstream prompt, route, turn, sampling, repeat and termination logic."""
    def __init__(self, backend, context):
        super().__init__(backend, context)
        engine = TransformersEngine(backend)
        self.session.engine = engine
        # HF has a local cache, so it needs no SGLang tokenizer-manager RPC.
        self.session.open = engine.open
        self.session.close = engine.close


class Backend:
    supports_decode_options_override = True
    supports_proprioception_options = True
    supports_chat_attachments = False
    action_temperature_max = 1.0
    engine = None
    force_opening_reasoning = prevent_repeats = adaptive_action_temperature = True
    default_sampling = REAL

    def __init__(self, path):
        self.lock = asyncio.Lock()
        self.policy = Policy(path, max_input_tokens=CONTEXT)
        pr = self.policy.protocol
        self.processor = FastProtocolProcessor()
        self.fsq = self
        self.session_cfg = SimpleNamespace(newline_token_id=self.policy.newline_token_id,
                                           max_context_tokens=CONTEXT, max_text_tokens=2048)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").eval().cuda()
        import transformers
        self.gdn = [m for m in self.model.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet"]
        if transformers.__version__ != "5.5.1" or not self.gdn:
            raise RuntimeError("Revalidate GDN continuation for this Transformers version")
        if self.model.config.text_config.vocab_size != pr.vocabulary_size:
            raise ValueError("Unexpected Ora vocabulary")

    async def decode(self, ids):
        return self.policy.decode(ids)

    async def open_session(self, context):
        return Session(self, context)


async def main(path, port):
    backend = Backend(path)
    cfg = backend.policy.model_cfg
    checksums = (path / ".download/SHA256SUMS").read_text().splitlines()
    digest = next(line.split()[0] for line in checksums if line.split()[-1] == "model.safetensors")
    config = StreamingServerCfg(
        checkpoint_sha256=digest, config_sha256=hashlib.sha256((path/"action_config.json").read_bytes()).hexdigest(),
        camera_keys=CAMERAS, camera_shapes=((540,960,3),(360,640,3),(360,640,3)), state_dim=20,
        action_space_id=EMBODIMENT, action_horizon=cfg.emitted_action_horizon, action_dim=20,
        replan_stride=cfg.trained_replan_stride, action_start_offset_steps=cfg.trained_action_start_offset_steps,
        max_context_tokens=CONTEXT, port=port, server_id="ora-hf-stream")
    async with StreamingInferenceServer(backend, config).serve():
        logging.info("Ready for streaming episodes on 127.0.0.1:%d", port)
        await asyncio.Future()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", default=18371, type=int)
    args = parser.parse_args()
    asyncio.run(main(args.checkpoint, args.port))
