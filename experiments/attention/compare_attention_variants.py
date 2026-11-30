"""Compare ECA and CBAM against matched no-SE, SE16 and SE8 reference runs."""
import argparse
import csv
import msvcrt
import time

from experiments.attention.compare_attention_backbones import compare_model_group, paired_change
from experiments.training_optimization.run_training import RESNET, RESULTS, Queue, write_json


OUT = RESULTS / "E35_attention_variants"
EXTENDED = RESULTS / "E33_E34_attention_backbones"
RUNS = {
    "no_attention": RESNET,
    "SE16": "E09_R10_seed42",
    "SE8": "E09_SE8_seed42",
    "ECA": "E35_eca_seed42",
    "CBAM": "E35_cbam_seed42",
}


def compare(queue):
    if not (RESULTS / RUNS["SE8"] / "summary.json").is_file():
        queue.run(RUNS["SE8"], "se32", attention_reduction=8)
    for key, model in (("ECA", "eca32"), ("CBAM", "cbam32")):
        queue.run(RUNS[key], model)
    data = compare_model_group(RUNS)
    pairs = {key: paired_change(data, key, "no_attention") for key in RUNS if key != "no_attention"}
    rows = {key: row[0] for key, row in data.items()}
    order = sorted(rows, key=lambda key: (
        -rows[key]["val_accuracy"], rows[key]["val_loss"], rows[key]["parameters"],
    ))
    columns = ("run", "val_accuracy", "val_loss", "best_epoch", "parameters", "seconds", "peak_memory_mib")
    with (OUT / "validation_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("attention", *columns, "parameters_added", "paired_difference_pp"))
        for key in order:
            row = rows[key]
            writer.writerow((key, *(row[column] for column in columns), row["parameters"] - rows["no_attention"]["parameters"],
                             pairs.get(key, {}).get("difference_pp", 0)))
    write_json(OUT / "evidence.json", {
        "scope": "60 epochs, CIFAR ResNet-18, original split, seed 42, no random erasing.",
        "rows": rows, "rank": order, "paired_vs_no_attention": pairs,
        "stage_widths": [64, 128, 256, 512], "eca_kernel_sizes": [3, 5, 5, 5],
        "cbam_channel_ratio": 16, "cbam_spatial_kernel": 7,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-slot", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    queue = Queue(additional_interaction=False)
    queue.path = OUT / "training_status.json"
    with (RESULTS / "training_queue.lock").open("a+b") as lock:
        while True:
            if (RESULTS / "pause_requested").exists():
                queue.update("paused")
                return
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                if not args.wait_for_slot:
                    raise
                queue.update("waiting_for_gpu")
                time.sleep(20)
            else:
                break
        try:
            compare(queue)
        except Exception as error:
            queue.update("failed", error=error)
            raise
        queue.update("complete")


if __name__ == "__main__":
    main()
