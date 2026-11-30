import json
import random
import statistics
from time import perf_counter

import numpy as np
import torch

from experiments.training_optimization.collect_training_milestone import status
from src.inference.prediction import model_bundle, prepare
from experiments.training_optimization.run_training import BASE, RESULTS, RESNET, TUNED, summary_in, write_json
from src.data.dataset import CifarData
from src.data.prepare_data import load_json


def infer(bundle, inputs, rule, temperature, threshold):
    model, size, mean, std, _ = bundle
    outputs = (model(prepare(inputs, size, mean, std)) / temperature).softmax(1)
    if rule == "single":
        return outputs, 0
    if rule == "all_flip":
        flipped = model(prepare(inputs.flip((-1,)), size, mean, std))
        return (outputs + (flipped / temperature).softmax(1)) / 2, len(inputs)
    needed = torch.nonzero(outputs.max(1).values < threshold).flatten()
    if needed.numel():
        flipped = model(prepare(inputs[needed].flip((-1,)), size, mean, std))
        outputs[needed] = (outputs[needed] + (flipped / temperature).softmax(1)) / 2
    return outputs, needed.numel()


@torch.inference_mode()
def measure(bundle, data, temperature, threshold, batch_size, policies):
    generator = torch.Generator(device="cpu").manual_seed(20261125)
    order = data.val[torch.randperm(len(data.val), generator=generator).to("cuda")]
    rounds = 128 if batch_size == 1 else 48
    warmup = order[:batch_size]
    for policy in policies:
        for _ in range(15):
            infer(bundle, data.images[warmup].float().div_(255), policy, temperature, threshold)
    torch.cuda.synchronize()
    times = {policy: [] for policy in policies}
    extras = {policy: 0 for policy in policies}
    peak = {policy: 0 for policy in policies}
    scheduler = random.Random(20261125)
    for batch in order[:rounds * batch_size].split(batch_size):
        commands = list(policies)
        scheduler.shuffle(commands)
        for policy in commands:
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            inputs = data.images[batch].float().div_(255)
            result, additional = infer(bundle, inputs, policy, temperature, threshold)
            result.argmax(1)
            torch.cuda.synchronize()
            times[policy].append((perf_counter() - start) * 1000)
            peak[policy] = max(peak[policy], torch.cuda.max_memory_allocated())
            extras[policy] += additional
    return {policy: {"repeats": rounds, "median_ms": statistics.median(times[policy]),
                     "p90_ms": float(np.quantile(times[policy], 0.9)),
                     "throughput_per_s": batch_size * rounds * 1000 / sum(times[policy]),
                     "peak_allocated_mib": peak[policy] / 2**20,
                     "measured_extra_fraction": extras[policy] / (rounds * batch_size),
                     "times_ms": times[policy]} for policy in policies}


def main():
    if status()["state"] != "complete":
        raise ValueError("Run latency measurements after training is complete and the GPU is idle")
    gate = load_json(RESULTS / "E21_gating" / "evidence.json")
    data = CifarData("cuda")
    rows = {}
    for name in (BASE, RESNET, "E10_R11_seed42", TUNED):
        bundle = model_bundle(name, "cuda")
        summary = summary_in(name)
        rules = ("single", "all_flip", "gate") if name == TUNED else ("single",)
        temp = gate["temperature"] if name == TUNED else 1.0
        rows[name] = {"input_size": bundle[1], "parameters": summary["parameter_count"],
                      "training_seconds": summary["elapsed_train_val_seconds"],
                      "training_peak_mib": summary["peak_allocated_mib"],
                      "validation_accuracy_gpu_amp": summary["best_val"]["accuracy"],
                      "batch": {str(batch): measure(bundle, data, temp, gate["chosen_threshold"], batch, rules)
                                for batch in (1, 64)}}
        print(name, flush=True)
        del bundle
    folder = RESULTS / "E22_inference_cost"
    folder.mkdir(parents=True, exist_ok=True)
    payload = {"device": torch.cuda.get_device_name(), "dtype": "float32", "scope": "Inputs reside on GPU. Timed path includes selection, float conversion, normalization, resize, model, optional flip, score fusion, final argmax and synchronization. Excludes reading from disk and initial host transfer.",
               "batch_sizes": [1, 64], "latency_ms_unit": "per batch", "peak_memory": "absolute CUDA allocated memory, including the same resident dataset",
               "temperature": gate["temperature"], "threshold": gate["chosen_threshold"], "rows": rows}
    write_json(folder / "evidence.json", payload)
    print(json.dumps({name: {key: {rule: v["median_ms"] for rule, v in records.items()}
                            for key, records in row["batch"].items()} for name, row in rows.items()}))


if __name__ == "__main__":
    main()
