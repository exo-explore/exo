"""Opt-in, two-Mac test of the text decoder and its MLX ring boundary.

Run once on each Mac from the repo root, with matching host order and port.
Set PYTHONPATH=src/exo/worker/engines/mlx/models then run
python -m mistral_large5.tests.bridge --rank 0 --hosts IP0 IP1 --port PORT --model PATH
(use rank 1 on the other Mac). Use an isolated direct cable on a trusted network.
This sends unencrypted activations. It starts no exo discovery or API service.
Use --load-only to load and unload without opening any network connection.
The EXO pipeline wrapper test lives in test_mistral_large5.py.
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
from mlx.utils import tree_flatten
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
    load_only: bool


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


def _plan(
    path: Path, rank: int, group: mx.distributed.Group | None
) -> tuple[Model, int]:
    # Match the worker's lazy mlx-lm loader. The test also checks all shapes.
    loaded, _ = load_model(path, lazy=True, strict=True, get_model_classes=_classes)
    if not isinstance(loaded, Model) or len(loaded.layers) != 40:
        raise ValueError("Expected a 40-layer model")
    start = 20 * rank
    decoder = loaded.language_model.model
    decoder.layers = decoder.layers[start : start + 20]
    loaded.language_model.assign_endpoints(rank, 2, group)
    gc.collect()
    mx.clear_cache()
    planned = 0
    for _, value in tree_flatten(loaded.parameters()):
        if not isinstance(value, mx.array):
            raise TypeError("Expected an MLX parameter")
        planned += value.nbytes
    return loaded, planned


def _materialize(model: Model, swapouts: int) -> None:
    # Evaluate the stage's endpoint first, without a second embedding or head.
    decoder = model.language_model.model
    for edge in (
        decoder.embed_tokens,
        decoder.norm,
        decoder.wide_residual_readout,
        model.language_model.lm_head,
    ):
        if edge is not None:
            mx.eval(edge.parameters())
            mx.clear_cache()
            _check_memory(swapouts)
    for i, layer in enumerate(model.layers, 1):
        _check_memory(swapouts)
        mx.eval(layer.parameters())
        mx.clear_cache()
        _check_memory(swapouts)
        if i % 5 == 0:
            print(
                f"Loaded {i}/20 layers, MLX active {mx.get_active_memory():,} bytes",
                flush=True,
            )
    if not 26_400_000_000 < mx.get_active_memory() < 26_900_000_000:
        raise MemoryError(
            f"Unexpected oQ4e shard size {mx.get_active_memory():,} bytes"
        )


def _step(
    model: Model, cache: list[Cache], tokens: list[int], group: mx.distributed.Group
) -> int:
    language = model.language_model
    decoder = language.model
    h = decoder.embed(mx.array([tokens]))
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
    logits = language.project(hidden, prefill=False)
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
    parser.add_argument("--load-only", action="store_true")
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
    print(f"Rank {options.rank}, {len(tokens)} prompt tokens", flush=True)
    group = None if options.load_only else _ring(options)
    _check_memory(swapouts)
    model, planned = _plan(options.model, options.rank, group)
    if not 26_400_000_000 < planned < 26_900_000_000:
        raise MemoryError(f"Unexpected oQ4e shard size {planned:,} bytes")
    # Cap MLX wiring to the local weights plus 600 MB of workspace. Stay
    # within Apple's device recommendation and leave system settings alone.
    recommended = int(mx.device_info()["max_recommended_working_set_size"])
    budget = planned + 600_000_000
    if budget > recommended:
        raise MemoryError("Shard and workspace exceed the recommended working set")
    print(f"Planned {planned:,} bytes, MLX wiring {budget:,} bytes", flush=True)
    previous = mx.set_wired_limit(budget)
    try:
        _materialize(model, swapouts)
        print(
            f"Rank {options.rank}, 20 layers loaded, MLX active {mx.get_active_memory():,} bytes",
            flush=True,
        )
        if group is not None:
            _generate(model, options, swapouts, group, tokens, tokenizer)
    finally:
        mx.synchronize()
        mx.set_wired_limit(previous)


def _generate(
    model: Model,
    options: Options,
    swapouts: int,
    group: mx.distributed.Group,
    tokens: list[int],
    tokenizer: TokenizerWrapper,
) -> None:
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
