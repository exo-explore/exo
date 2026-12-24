"""Opt-in, two-Mac test of the text decoder and its MLX ring boundary.

Run once on each Mac from the repo root, with matching host order and port.
Set PYTHONPATH=src/exo/worker/engines/mlx/models then run
python -m mistral_large5.tests.bridge --rank 0 --hosts IP0 IP1 --port PORT --model PATH
(use rank 1 on the other Mac). Use an isolated direct cable on a trusted network.
This sends unencrypted activations. It starts no exo discovery or API service.
Use --load-only to load and unload without opening any network connection.
Use --long on both ranks for fresh-cache retrieval at 8192, 16384, 32768 and
65536 formatted input tokens. The default is a short arithmetic smoke test.
The EXO pipeline wrapper test lives in test_mistral_large5.py.

The default strict guard stops on any new host swapout. On both Macs,
--memory-guard process keeps loading strict, then permits up to 16 MiB of
system swapouts in at most two sampling intervals across all prompts. It
requires normal pressure, at least 2 GB estimated inference headroom and
no new task swap-ins. It cannot establish which task owned swapped pages.
"""

import argparse
import gc
import hashlib
import json
import os
import re
import signal
import struct
import subprocess
import tempfile
import time
from ipaddress import IPv4Address
from pathlib import Path
from typing import cast

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mlx_lm.tokenizer_utils import load as load_tokenizer

from ..loading import materialize_endpoints, plan_stage
from ..model import Cache, Model
from .memory_guard import MemoryGuard

_PROMPT = "Two Macs each run 20 different layers of one model. No layers overlap. How many layers run in total? Answer in one sentence and show the calculation."
_CHUNK_SIZE = 128
_RETRIEVAL_PROMPT = (
    "The special object in the archive is a violet compass. "
    "Read the intervening records. RECORDS_BEGIN RECORDS_END "
    "What is the special object in the archive? Reply with only its color and noun."
)
# NemoSplit retrieval inputs. Hash big-endian uint32 token IDs, including the
# chat template, to detect tokenizer or template drift before opening the ring.
_INPUT_HASHES = {
    8192: "76f2822c43c7fc8627f4d1bc3e4d0c197c4ed0e4199fc59cdf8e321bfaa0f77c",
    16384: "f4092bcf197b82a98af180586142d70ee61f786a233e731204000a0269acc300",
    32768: "f3855f0dc07bc39c644e1fc4e0f32e4958ece163e3c84a214f39e468083bb887",
    65536: "f07fe03f7b8444f22c828c9af40997e5f941232eb77b7bc5bc154727db8cb115",
}


class Options(argparse.Namespace):
    model: Path
    hosts: list[IPv4Address]
    port: int
    rank: int
    load_only: bool
    long: bool
    memory_guard: str


def _digest(tokens: list[int]) -> bytes:
    return hashlib.sha256(struct.pack(f">{len(tokens)}I", *tokens)).digest()


def _prompts(tokenizer: TokenizerWrapper, *, long: bool) -> list[list[int]]:
    prompt = _RETRIEVAL_PROMPT if long else _PROMPT
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
    )
    base = tokenizer.encode(text, add_special_tokens=False)
    if not long:
        if not 0 < len(base) <= _CHUNK_SIZE:
            raise ValueError("Unexpected prompt size")
        return [base]

    marker = tokenizer.encode(" RECORDS_END", add_special_tokens=False)
    (cut,) = [i for i in range(len(base)) if base[i : i + len(marker)] == marker]
    filler = tokenizer.encode(
        "".join(
            f" Record {i} describes a cedar tree near a river.\n" for i in range(400)
        ),
        add_special_tokens=False,
    )
    prompts: list[list[int]] = []
    for length, expected in _INPUT_HASHES.items():
        records = (filler * (1 + length // len(filler)))[: length - len(base)]
        tokens = base[:cut] + records + base[cut:]
        if len(tokens) != length or _digest(tokens).hex() != expected:
            raise ValueError(f"Retrieval prompt mismatch at {length} tokens")
        prompts.append(tokens)
    return prompts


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


def _plan(
    path: Path, rank: int, group: mx.distributed.Group | None
) -> tuple[Model, int]:
    loaded = plan_stage(path, 20 * rank, 20 * (rank + 1))
    if len(loaded.layers) != 20 or loaded.args.text_config.num_hidden_layers != 40:
        raise ValueError("Expected a 20-layer stage of a 40-layer model")
    loaded.language_model.assign_endpoints(rank, 2, group)
    gc.collect()
    mx.clear_cache()
    planned = 0
    for _, value in tree_flatten(loaded.parameters()):
        if not isinstance(value, mx.array):
            raise TypeError("Expected an MLX parameter")
        planned += value.nbytes
    return loaded, planned


def _materialize(model: Model, guard: MemoryGuard) -> None:
    guard.check()
    materialize_endpoints(model)
    guard.check()
    for i, layer in enumerate(model.layers, 1):
        guard.check()
        mx.eval(layer.parameters())
        mx.clear_cache()
        guard.check()
        if i % 5 == 0:
            print(
                f"Loaded {i}/20 layers, MLX active {mx.get_active_memory():,} bytes",
                flush=True,
            )
    if not 26_400_000_000 < mx.get_active_memory() < 26_900_000_000:
        raise MemoryError(
            f"Unexpected oQ4e shard size {mx.get_active_memory():,} bytes"
        )


def _forward(
    model: Model, cache: list[Cache], tokens: list[int], group: mx.distributed.Group
) -> mx.array:
    decoder = model.language_model.model
    h = decoder.embed(mx.array([tokens]))
    streams = mx.broadcast_to(
        h[:, :, None, :], (*h.shape[:2], decoder.num_streams, h.shape[-1])
    )
    if group.rank() == 1:
        streams = mx.distributed.recv_like(streams, 0, group=group)
        mx.eval(streams)
    for layer, entry in zip(model.layers, cache, strict=True):
        streams = layer(streams, cache=entry)
    # Some cache writes (e.g. pre-top-k index keys) aren't dependencies of
    # streams. Materialize them now to bound the lazy graph across chunks.
    states = tree_flatten([entry.state for entry in cache])
    mx.eval(streams, *[value for _, value in states if isinstance(value, mx.array)])
    if group.rank() == 0:
        mx.eval(mx.distributed.send(streams, 1, group=group))
    return streams


def _step(
    model: Model, cache: list[Cache], tokens: list[int], group: mx.distributed.Group
) -> int:
    streams = _forward(model, cache, tokens, group)
    language = model.language_model
    decoder = language.model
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


def _agree(group: mx.distributed.Group, record: bytes, label: str) -> None:
    local = mx.array(list(record), dtype=mx.int32)
    gathered = mx.distributed.all_gather(local, group=group)
    mx.eval(gathered)
    if not mx.array_equal(gathered, mx.concatenate([local, local])).item():
        raise ValueError(f"Ranks disagree on {label}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=[0, 1], required=True)
    parser.add_argument("--hosts", type=IPv4Address, nargs=2, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--memory-guard", choices=("strict", "process"), default="strict"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--load-only", action="store_true")
    mode.add_argument("--long", action="store_true")
    options = parser.parse_args(namespace=Options())
    signal.alarm(360)
    os.environ["HF_HUB_OFFLINE"] = "1"
    mx.set_cache_limit(64 * 1024 * 1024)
    guard = MemoryGuard(options.memory_guard)
    tokenizer = load_tokenizer(
        options.model, {"trust_remote_code": False, "local_files_only": True}
    )
    prompts = _prompts(tokenizer, long=options.long)
    group = None if options.load_only else _ring(options)
    if group is not None:
        policy = f"guard-v1:{guard.mode}:long={options.long}".encode()
        _agree(group, hashlib.sha256(policy).digest(), "test mode or memory guard")
    guard.check()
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
        _materialize(model, guard)
        mx.synchronize()
        guard.check()
        print(
            f"Rank {options.rank}, 20 layers loaded, MLX active {mx.get_active_memory():,} bytes",
            flush=True,
        )
        if group is not None:
            _agree(group, b"loaded", "loading")
            guard.begin_inference()
            if options.long:
                signal.alarm(1800)
            for tokens in prompts:
                _generate(model, options, guard, group, tokens, tokenizer)
            mx.synchronize()
            guard.check()
            _agree(group, b"checked", "final guard")
            print("Memory " + json.dumps(guard.metrics()), flush=True)
            result = (
                "no new swapouts"
                if guard.mode == "strict"
                else "process memory guard passed"
            )
            print(f"PASS 20/20, both ranks agreed, {result}", flush=True)
    finally:
        try:
            mx.synchronize()
        finally:
            mx.set_wired_limit(previous)
            signal.alarm(0)


def _generate(
    model: Model,
    options: Options,
    guard: MemoryGuard,
    group: mx.distributed.Group,
    tokens: list[int],
    tokenizer: TokenizerWrapper,
) -> None:
    print(f"Rank {options.rank}, {len(tokens)} prompt tokens", flush=True)
    cache = model.make_cache()
    mx.clear_cache()
    mx.reset_peak_memory()
    input_hash = _digest(tokens)
    guard.check()
    _agree(group, input_hash, "prompt")
    started = time.monotonic()
    position = 0
    while len(tokens) - position > _CHUNK_SIZE:
        _forward(model, cache, tokens[position : position + _CHUNK_SIZE], group)
        position += _CHUNK_SIZE
        guard.check()
        if position % 4096 == 0:
            print(f"Prefill {position}/{len(tokens)}", flush=True)
    generated = [_step(model, cache, tokens[position:], group)]
    first = time.monotonic()
    while generated[-1] != 2 and len(generated) < 128:
        if len(generated) % 16 == 0:
            guard.check()
        generated.append(_step(model, cache, generated[-1:], group))
    elapsed = time.monotonic() - first
    peak = mx.get_peak_memory()
    eos = generated[-1] == 2
    text = tokenizer.decode(
        generated[:-1] if eos else generated, skip_special_tokens=False
    )
    answer = text.rsplit("[/THINK]", 1)[-1].strip()
    correct = (
        answer.lower() == "violet compass"
        if options.long
        else bool(re.search(r"\b40\b", answer))
    )
    offsets = [
        cast(KVCache, entry[i]).offset
        for entry in cache
        if isinstance(entry, CacheList)
        for i in (0, 1)
    ]
    aligned = bool(offsets) and set(offsets) == {len(tokens) + len(generated) - 1}
    output_hash = _digest(generated)
    guard.check()
    print(
        json.dumps(
            {
                "rank": options.rank,
                "input_tokens": len(tokens),
                "input_sha256": input_hash.hex(),
                "output_tokens": len(generated),
                "output_sha256": output_hash.hex(),
                "answer": answer,
                "correct": correct,
                "eos": eos,
                "kv_offsets": offsets,
                "ttft_s": first - started,
                "decode_s": elapsed,
                "decode_tps": (len(generated) - 1) / elapsed if elapsed else None,
                "peak_bytes": peak,
                **guard.metrics(),
            }
        ),
        flush=True,
    )
    _agree(group, output_hash + bytes([correct, eos, aligned]), "output or validation")
    if not aligned:
        raise ValueError(f"Unexpected attention or indexer cache offsets: {offsets}")
    if not correct or not eos:
        raise ValueError("Expected a correct answer ending with EOS")


if __name__ == "__main__":
    main()
