"""Measure the E44 inference pipeline on GPU-resident inputs."""
import random
from time import perf_counter

import numpy as np
import torch

from experiments.efficient_inference.compare_final_gating import OUT, temperatures, uncertainty
from src.inference.prediction import model_bundle, prepare
from experiments.training_optimization.run_training import write_json
from src.data.dataset import CifarData
from src.data.prepare_data import file_digest, load_json


STAGES = ("preprocess_original", "forward_original", "score_and_collect",
          "forward_flipped", "fusion_writeback")


def infer(bundle, data, indices, policy, temp, threshold, events=None):
    model, size, mean, std, _ = bundle
    host = [perf_counter()] if events is not None else None

    def mark(index):
        if events is not None:
            events[index].record()
            host.append(perf_counter())

    if events is not None:
        events[0].record()
    images = data.images[indices].float().div_(255)
    prepared = prepare(images, size, mean, std)
    mark(1)
    initial = model(prepared)
    mark(2)
    original = (initial / temp).softmax(1)
    if policy == "all_flip":
        flipped_images = images.flip((-1,))
        needed = None
    elif policy == "single":
        flipped_images = None
        needed = None
    else:
        needed = torch.where(uncertainty(original, policy) >= threshold)[0]
        flipped_images = images[needed].flip((-1,)) if len(needed) else None
    mark(3)
    flipped = None if flipped_images is None else (
        model(prepare(flipped_images, size, mean, std)) / temp).softmax(1)
    mark(4)
    extra = 0 if flipped is None else len(flipped)
    if flipped is not None:
        if needed is None:
            original = (original + flipped) / 2
        else:
            original[needed] = (original[needed] + flipped) / 2
    original.argmax(1)
    mark(5)
    return extra, host


def percentiles(values):
    return dict(median_ms=float(np.median(values)), p90_ms=float(np.quantile(values, .9)))


@torch.inference_mode()
def profile(bundle, data, policies, batch_size):
    count = 120 if batch_size == 1 else 48
    generator = torch.Generator().manual_seed(20261125)
    order = data.val[torch.randperm(len(data.val), generator=generator).cuda()]
    batches = order[:count*batch_size].split(batch_size)
    records = {rule: {"plain_ms": [], "extra": [], "max_allocated": 0, "trace": []} for rule in policies}
    for rule, (temp, cutoff, source) in policies.items():
        for indices in batches[:12]:
            infer(bundle, data, indices, source, temp, cutoff)
    torch.cuda.synchronize()
    for instrumented in (False, True):
        if instrumented and batch_size == 1:
            continue
        scheduler = random.Random(20261125)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES) + 1)] if instrumented else None
        for batch in batches:
            order = list(policies)
            scheduler.shuffle(order)
            for rule in order:
                temp, cutoff, source = policies[rule]
                track = records[rule]
                if not instrumented:
                    torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                extra, host = infer(bundle, data, batch, source, temp, cutoff, events)
                torch.cuda.synchronize()
                elapsed = (perf_counter() - start) * 1000
                if events is None:
                    track["plain_ms"].append(elapsed)
                    track["extra"].append(extra)
                    track["max_allocated"] = max(track["max_allocated"], torch.cuda.max_memory_allocated())
                else:
                    track["trace"].append(dict(elapsed_ms=elapsed, add_views=extra,
                                              gpu_ms={k: a.elapsed_time(b) for k, a, b in zip(STAGES, events, events[1:])},
                                              host_ms={k: (b - a) * 1000 for k, a, b in zip(STAGES, host, host[1:])}))
    result = {}
    for rule, row in records.items():
        elapsed = row["plain_ms"]
        summary = dict(percentiles(elapsed), throughput_per_s=batch_size * count * 1000 / sum(elapsed),
                       peak_allocated_mib=row["max_allocated"] / 2**20,
                       measured_extra_fraction=sum(row["extra"]) / (batch_size * count),
                       wall_time_ms=elapsed, extra_per_batch=row["extra"])
        if row["trace"]:
            traces = row["trace"]
            slowest = sorted(traces, key=lambda x: x["elapsed_ms"], reverse=True)[:int(np.ceil(len(traces) / 10))]
            summary["separate_trace"] = {
                "all_batches": {kind: {k: percentiles([x[kind][k] for x in traces]) for k in STAGES}
                                for kind in ("gpu_ms", "host_ms")},
                "slowest_batch_medians": {kind: {k: float(np.median([x[kind][k] for x in slowest])) for k in STAGES}
                                           for kind in ("gpu_ms", "host_ms")},
                "slowest_batch_extra_view_median": float(np.median([x["add_views"] for x in slowest])),
                "rows": traces,
            }
        result[rule] = summary
    return result


def main():
    torch.set_num_threads(4)
    path = OUT / "frozen_protocol.json"
    protocol = load_json(path)
    data = CifarData("cuda")
    assert data.split_sha256 == protocol["split_sha256"]
    models = {}
    for name, row in protocol["models"].items():
        bundle = model_bundle(row["run"], "cuda")
        assert bundle[-1] == row["checkpoint_sha256"]
        temp = row["temperature"]
        gates = dict.fromkeys(("cal_max", row["chosen_calibrated_rule"]))
        policies = {"single": (temp, None, "single"), "all_flip": (temp, None, "all_flip")}
        policies.update({rule: (temperatures(rule, temp), row["validation"][rule]["threshold"], rule) for rule in gates})
        models[name] = {str(size): profile(bundle, data, policies, size) for size in (1, 64)}
        print(name, {key: round(row["p90_ms"], 3) for key, row in models[name]["64"].items()}, flush=True)
        del bundle
    write_json(OUT / "latency.json", {
        "protocol_sha256": file_digest(path, "sha256"),
        "device": torch.cuda.get_device_name(),
        "scope": "FP32; original data resident on GPU; original prep, forward, gating and fusion included; "
                 "GPU event and host dispatch intervals measured separately from uninstrumented wall time",
        "models": models,
    })


if __name__ == "__main__":
    main()
