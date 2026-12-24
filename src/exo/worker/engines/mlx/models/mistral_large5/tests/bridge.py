"""Opt-in, two-Mac test of the text decoder and its MLX ring boundary.

Run once on each Mac from the repo root, with matching host order and port.
Set PYTHONPATH=src/exo/worker/engines/mlx/models then run
python -m mistral_large5.tests.bridge --rank 0 --hosts IP0 IP1 --port PORT --model PATH
(use rank 1 on the other Mac). Use an isolated direct cable on a trusted network.
This sends unencrypted activations. It starts no exo discovery or API service.
The full exo worker test lives in test_model.py.
"""

import argparse
import gc
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from ipaddress import IPv4Address
from pathlib import Path

import mlx.core as mx
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tokenizer_utils import load as load_tokenizer
from mlx_lm.utils import load_model

from ..model import Cache, Model, ModelArgs

_PROMPT = "Two Macs each run 20 different layers of one model. No layers overlap. How many layers run in total? Answer in one sentence and show the calculation."


class Options(argparse.Namespace):
    model: Path
    hosts: list[IPv4Address]
    port: int
    rank: int


def _check_memory(initial_swapouts: int | None = None, required: int = 0) -> int:
    raw = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    page = re.search(r"page size of (\d+) bytes", raw)
    if not page:
        raise RuntimeError("Unknown vm_stat output")
    stats = {
        entry[1]: int(entry[2])
        for entry in re.finditer(r"^([^:\n]+):\s+(\d+)\.", raw, re.MULTILINE)
    }
    available = int(page[1]) * sum(
        stats[name] for name in ("Pages free", "File-backed pages", "Pages purgeable")
    )
    pressure = int(
        subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True
        )
    )
    swapouts = stats["Swapouts"]
    if (
        pressure != 1
        or available < required
        or (initial_swapouts is not None and initial_swapouts != swapouts)
    ):
        raise MemoryError(
            f"Stopped at {available:,} available bytes, pressure {pressure}, "
            f"swapouts {initial_swapouts} -> {swapouts}"
        )
    return swapouts


def _ring(options: Options) -> mx.distributed.Group:
    first, second = options.hosts
    if first == second or not 1024 <= options.port <= 65535:
        raise ValueError(
            "Specify two distinct bridge addresses and an unprivileged port"
        )
    if any(not host.is_link_local for host in options.hosts):
        raise ValueError("Use the two Thunderbolt Bridge IPv4 link-local addresses")
    local = subprocess.check_output(
        ["/usr/sbin/ipconfig", "getifaddr", "bridge0"], text=True
    )
    if IPv4Address(local.strip()) != options.hosts[options.rank]:
        raise ValueError("Rank's host does not match bridge0")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "hosts.json"
        path.write_text(
            json.dumps([f"{host}:{options.port}" for host in options.hosts])
        )
        os.environ["MLX_HOSTFILE"] = str(path)
        os.environ["MLX_RANK"] = str(options.rank)
        group = mx.distributed.init(backend="ring", strict=True)
    if group.size() != 2 or group.rank() != options.rank:
        raise RuntimeError("Unexpected MLX ring")
    return group


def _classes(config: dict[str, object]) -> tuple[type[Model], type[ModelArgs]]:
    if config.get("model_type") != "mistral_large5":
        raise ValueError("Expected a NemoChonk Nano checkpoint")
    return Model, ModelArgs


def _load(options: Options, swapouts: int) -> Model:
    loaded, _ = load_model(
        options.model, lazy=True, strict=True, get_model_classes=_classes
    )
    if not isinstance(loaded, Model) or len(loaded.layers) != 40:
        raise ValueError("Expected a 40-layer model")
    start = 20 * options.rank
    decoder = loaded.language_model.model
    decoder.layers = decoder.layers[start : start + 20]
    # Discard the other rank's lazy load graph before evaluating this rank.
    gc.collect()
    mx.clear_cache()
    for i, layer in enumerate(loaded.layers, start):
        _check_memory(swapouts)
        mx.eval(layer.parameters())
        gc.collect()
        mx.clear_cache()
        time.sleep(0.15)
        _check_memory(swapouts)
        if (i + 1) % 5 == 0:
            print(
                f"Through layer {i}, MLX active {mx.get_active_memory():,} bytes",
                flush=True,
            )
    mx.eval(loaded.parameters())
    _check_memory(swapouts)
    if not 27_000_000_000 < mx.get_active_memory() < 28_000_000_000:
        raise MemoryError(
            f"Unexpected oQ4e shard size {mx.get_active_memory():,} bytes"
        )
    return loaded


def _step(
    model: Model, cache: list[Cache], tokens: list[int], group: mx.distributed.Group
) -> int:
    language = model.language_model
    decoder = language.model
    h = decoder.embed_tokens(mx.array([tokens]))
    streams = mx.broadcast_to(
        h[:, :, None, :], (*h.shape[:2], decoder.num_streams, h.shape[-1])
    )
    if group.rank() == 1:
        streams = mx.distributed.recv_like(streams, 0, group=group)
        mx.eval(streams)
    for layer, entry in zip(model.layers, cache, strict=True):
        streams = layer(streams, cache=entry)
    mx.eval(streams)
    if group.rank() == 0:
        mx.eval(mx.distributed.send(streams, 1, group=group))
    # exo's PipelineLastLayer replicates the last rank's streams before readout.
    gathered = mx.distributed.all_gather(streams, group=group)
    mx.eval(gathered)
    hidden = decoder.wide_residual_readout(gathered[-1:, -1:], decoder.norm)
    logits = language.lm_head(hidden.astype(mx.float32))
    if not mx.all(mx.isfinite(logits)).item():
        raise ValueError("Non-finite logits")
    result = mx.distributed.all_gather(mx.argmax(logits, axis=-1), group=group)
    mx.eval(result)
    if result[0, 0].item() != result[1, 0].item():
        raise ValueError("Ranks disagree on greedy token")
    return int(result[0, 0].item())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=[0, 1], required=True)
    parser.add_argument("--hosts", type=IPv4Address, nargs=2, required=True)
    parser.add_argument("--port", type=int, required=True)
    options = parser.parse_args(namespace=Options())
    signal.alarm(360)
    os.environ["HF_HUB_OFFLINE"] = "1"
    mx.set_cache_limit(64 * 1024 * 1024)
    swapouts = _check_memory(required=28_500_000_000)
    tokenizer = load_tokenizer(
        options.model, {"trust_remote_code": False, "local_files_only": True}
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": _PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
    )
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not 0 < len(tokens) <= 128:
        raise ValueError("Unexpected prompt size")
    print(f"Rank {options.rank}, {len(tokens)} prompt tokens, connecting", flush=True)
    group = _ring(options)
    # Match exo's set_wired_limit_for_model. This is per-process MLX state.
    recommended = int(mx.device_info()["max_recommended_working_set_size"])
    print(f"Recommended working set {recommended:,} bytes", flush=True)
    previous = mx.set_wired_limit(recommended)
    try:
        _generate(options, swapouts, group, tokens, tokenizer)
    finally:
        mx.synchronize()
        mx.set_wired_limit(previous)


def _generate(
    options: Options,
    swapouts: int,
    group: mx.distributed.Group,
    tokens: list[int],
    tokenizer: TokenizerWrapper,
) -> None:
    model = _load(options, swapouts)
    cache = model.make_cache()
    generated: list[int] = []
    started = time.monotonic()
    for step in range(128):
        if step % 16 == 0:
            _check_memory(swapouts)
        token = _step(model, cache, tokens, group)
        generated.append(token)
        if token == 2:
            break
        tokens = [token]
    _check_memory(swapouts)
    print(
        f"Rank {options.rank}, {len(generated)} tokens in {time.monotonic() - started:.3f}s, MLX peak {mx.get_peak_memory():,} bytes"
    )
    answer = tokenizer.decode(generated, skip_special_tokens=False).split("[/THINK]")[
        -1
    ]
    print(answer)
    if not re.search(r"\b40\b", answer) or generated[-1] != 2:
        raise ValueError("Expected a complete answer with 40 layers")
    print("PASS 20/20, both ranks agreed, no new swapouts")


if __name__ == "__main__":
    main()
