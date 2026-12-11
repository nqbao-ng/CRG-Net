"""Evaluate CRG-Net checkpoints on the IEMOCAP or MELD test split."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch
from sklearn.metrics import accuracy_score, f1_score

from crg_net.data_loader import GraphSmileDataset
from crg_net.inference import DATA_FILES, asset_directory, predict_checkpoint


CLASSES = {
    "IEMOCAP": ("Happy", "Sad", "Neutral", "Angry", "Excited", "Frustrated"),
    "MELD": ("Neutral", "Surprise", "Fear", "Sadness", "Joy", "Disgust", "Anger"),
}


def write_predictions(path, predictions, classes):
    records = [
        {"dialogue_id": dialogue, "utterance_index": index,
         "gold_id": gold, "predicted_id": predicted,
         "gold_label": classes[gold], "predicted_label": classes[predicted]}
        for (dialogue, index), (gold, predicted) in predictions.items()
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=str.upper, choices=tuple(DATA_FILES))
    parser.add_argument("--checkpoint", type=Path, help="Evaluate one checkpoint instead of the default three")
    parser.add_argument("--data-path", type=Path, help="Path to the pre-extracted feature pickle")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, help="Write one prediction JSON per checkpoint")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    cuda = torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        parser.error("CUDA is unavailable")
    device_name = "cuda" if cuda else "cpu"
    device = torch.device(device_name if args.device == "auto" else args.device)
    data_path = args.data_path or asset_directory("data_extractor") / DATA_FILES[args.dataset]
    checkpoints = [args.checkpoint] if args.checkpoint else [
        asset_directory("checkpoint") / f"{args.dataset}_checkpoint{i:02d}.pt" for i in range(1, 4)
    ]
    for path in (data_path, *checkpoints):
        if not path.is_file():
            parser.error(f"file not found: {path}")

    testset = GraphSmileDataset(data_path, args.dataset, "test")
    classes = CLASSES[args.dataset]
    scores = []
    print(f"{args.dataset} test split | device: {device}", flush=True)
    print(f"{'Checkpoint':<29} {'Seed':>5} {'Epoch':>5} {'N':>6} "
          f"{'Acc. (%)':>10} {'wF1 (%)':>10} {'Macro-F1 (%)':>13}", flush=True)
    for path in checkpoints:
        try:
            metadata, predictions = predict_checkpoint(path, args.dataset, testset, args.batch_size, device)
        except ValueError as error:
            parser.error(str(error))
        gold, predicted = zip(*predictions.values())
        score = (
            100 * accuracy_score(gold, predicted),
            100 * f1_score(gold, predicted, average="weighted", zero_division=0),
            100 * f1_score(gold, predicted, average="macro", zero_division=0),
        )
        scores.append(score)
        seed = metadata["seed"] if metadata["seed"] is not None else "-"
        epoch = metadata["epoch"] if metadata["epoch"] is not None else "-"
        print(f"{path.name:<29} {seed:>5} {epoch:>5} {len(gold):>6} "
              f"{score[0]:>10.2f} {score[1]:>10.2f} {score[2]:>13.2f}", flush=True)
        if args.output_dir:
            write_predictions(args.output_dir / f"{path.stem}_predictions.json", predictions, classes)

    if len(scores) > 1:
        aggregate = " | ".join(f"{name} {mean(values):.2f} ± {stdev(values):.2f}"
                               for name, values in zip(("Acc.", "wF1", "Macro-F1"), zip(*scores)))
        print(f"Mean ± SD (%): {aggregate}", flush=True)


if __name__ == "__main__":
    main()
