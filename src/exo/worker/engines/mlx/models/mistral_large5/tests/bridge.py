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
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tokenizer_utils import load as load_tokenizer
from pydantic import BaseModel, ConfigDict

from ..model import Cache, DecoderLayer, Model, ModelArgs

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


class _Layout(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    weight_map: dict[str, str]


class _Quantization(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    quantization: dict[str, str | int | dict[str, str | int]]


class _Reader:
    """Read only the files for one layer. Keep global quantization paths."""

    def __init__(self, path: Path) -> None:
        self.path = path
        raw = (path / "config.json").read_bytes()
        self.args = ModelArgs.model_validate_json(raw)
        self.quantization = _Quantization.model_validate_json(raw).quantization
        self.index = _Layout.model_validate_json(
            (path / "model.safetensors.index.json").read_bytes()
        ).weight_map

    def install(self, module: nn.Module, prefix: str = "") -> None:
        selected: dict[str, list[str]] = {}
        for name, shard in self.index.items():
            if prefix:
                if not name.startswith(prefix):
                    continue
            elif not name.startswith(
                (
                    "language_model.model.embed_tokens.",
                    "language_model.model.norm.",
                    "language_model.model.wide_residual_readout.",
                    "language_model.lm_head.",
                )
            ):
                continue
            if not re.fullmatch(r"model[-\w]*\.safetensors", shard):
                raise ValueError(f"Invalid checkpoint shard name {shard!r}")
            selected.setdefault(shard, []).append(name)
        weights: dict[str, mx.array] = {}
        for shard, names in selected.items():
            tensors = mx.load(str(self.path / shard))
            if not isinstance(tensors, dict):
                raise ValueError(f"Expected a tensor map in {shard}")
            for name in names:
                weights[name.removeprefix(prefix)] = tensors[name]
            del tensors

        def quantize(path: str, _: nn.Module) -> bool | dict[str, int | str]:
            if f"{path}.scales" not in weights:
                return False
            override = self.quantization.get(prefix + path)
            return override if isinstance(override, dict) else True

        nn.quantize(
            module,
            group_size=int(str(self.quantization["group_size"])),
            bits=int(str(self.quantization["bits"])),
            mode=str(self.quantization["mode"]),
            class_predicate=quantize,
        )
        module.load_weights(list(weights.items()), strict=True)
        module.eval()


def _materialize(module: nn.Module, swapouts: int) -> None:
    # Stagger the large packed expert matrices instead of issuing both
    # half-gigabyte reads in the same burst.
    for _, value in tree_flatten(module.parameters()):
        if not isinstance(value, mx.array):
            raise TypeError("Expected an MLX parameter")
        mx.eval(value)
        if value.nbytes > 256 * 1024**2:
            mx.clear_cache()
            time.sleep(0.25)
            _check_memory(swapouts)
    gc.collect()
    mx.clear_cache()
    _check_memory(swapouts)


def _load(options: Options, swapouts: int) -> Model:
    reader = _Reader(options.model)
    if reader.args.text_config.num_hidden_layers != 40:
        raise ValueError("Expected a 40-layer model")
    loaded = Model(reader.args)
    start = 20 * options.rank
    decoder = loaded.language_model.model
    # Release all initializers before any checkpoint tensors are read.
    decoder.layers = list[DecoderLayer]()
    gc.collect()
    mx.clear_cache()
    reader.install(loaded)
    _materialize(loaded, swapouts)
    for i in range(start, start + 20):
        _check_memory(swapouts)
        layer = DecoderLayer(reader.args.text_config, i)
        reader.install(layer, f"language_model.model.layers.{i}.")
        _materialize(layer, swapouts)
        decoder.layers.append(layer)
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
    print(
        f"Rank {options.rank}, {len(tokens)} prompt tokens, loading before ring initialization",
        flush=True,
    )
    # Match exo's set_wired_limit_for_model. This is per-process MLX state.
    recommended = int(mx.device_info()["max_recommended_working_set_size"])
    print(f"Recommended working set {recommended:,} bytes", flush=True)
    previous = mx.set_wired_limit(recommended)
    try:
        model = _load(options, swapouts)
        print(
            f"Rank {options.rank}, 20 layers loaded before ring initialization",
            flush=True,
        )
        if options.load_only:
            return
        group = _ring(options)
        _check_memory(swapouts)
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
