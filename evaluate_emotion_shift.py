"""Score emotion recognition on shift and non-shift test utterances."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score

from CRG3.data_loader import GraphSmileDataset
from CRG3.inference import DATA_FILES, asset_directory, predict_checkpoint


GROUPS = ("shift", "non-shift")
FIRST_TURN = "first same-speaker turn"
FIELDS = ("dataset", "model", "group", "utterances", "accuracy_pct", "weighted_f1_pct")


def test_targets(testset):
    """Track the last gold emotion of each speaker within each dialogue."""
    targets = {}
    for dialogue in testset:
        previous_emotion = {}
        dialogue_id = str(dialogue["id"])
        for index, (speaker, label) in enumerate(zip(dialogue["speaker"], dialogue["label"])):
            label = int(label)
            previous = previous_emotion.get(speaker)
            if previous is None:
                group = FIRST_TURN
            else:
                group = "shift" if label != previous else "non-shift"
            targets[dialogue_id, index] = (label, group)
            previous_emotion[speaker] = label
    return targets


def read_predictions(path):
    """Read the repository's per-utterance prediction JSON format."""
    with path.open(encoding="utf-8-sig") as handle:
        records = json.load(handle)
    predictions = {}
    for row in records:
        key = (str(row["dialogue_id"]), row["utterance_index"])
        if key in predictions:
            raise ValueError(f"{path}: duplicate prediction for {key}")
        predictions[key] = (row["gold_id"], row["predicted_id"])
    return predictions


def score_predictions(dataset, name, targets, predictions, num_classes):
    missing = targets.keys() - predictions.keys()
    extra = predictions.keys() - targets.keys()
    if missing or extra:
        raise ValueError(f"{name}: expected the official test split, "
                         f"with {len(missing)} predictions missing and {len(extra)} extra")

    pairs = {group: [] for group in GROUPS}
    for key, (label, group) in targets.items():
        saved_label, prediction = predictions[key]
        if saved_label != label:
            raise ValueError(f"{name}: gold label differs from the test set for {key}")
        if type(prediction) is not int or not 0 <= prediction < num_classes:
            raise ValueError(f"{name}: invalid predicted class for {key}: {prediction!r}")
        if group in pairs:
            pairs[group].append((label, prediction))

    rows = []
    for group, group_pairs in pairs.items():
        accuracy, weighted_f1 = None, None
        if group_pairs:
            labels, predicted = zip(*group_pairs)
            accuracy = round(100 * accuracy_score(labels, predicted), 4)
            weighted_f1 = round(100 * f1_score(labels, predicted, average="weighted", zero_division=0), 4)
        rows.append(dict(dataset=dataset, model=name, group=group, utterances=len(group_pairs),
                         accuracy_pct=accuracy, weighted_f1_pct=weighted_f1))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=str.upper, choices=tuple(DATA_FILES))
    parser.add_argument("--data-path", type=Path, help="GraphSmile feature pickle for this dataset")
    parser.add_argument("--predictions", nargs=2, action="append", metavar=("MODEL", "JSON"), default=[],
                        help="Score a saved test_predictions.json file. May be repeated.")
    parser.add_argument("--checkpoint", nargs=2, action="append", metavar=("MODEL", "PT"), default=[],
                        help="Run inference from a CRG-Net checkpoint. May be repeated.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, help="Optional output CSV")
    args = parser.parse_args()
    if not (args.checkpoint or args.predictions):
        parser.error("provide at least one --checkpoint or --predictions")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    model_names = [name for name, _ in args.checkpoint + args.predictions]
    if len(set(model_names)) != len(model_names):
        parser.error("give each evaluated model or run a unique name")
    if args.checkpoint and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    feature_name = DATA_FILES[args.dataset]
    legacy_path = Path("data") / feature_name
    data_path = args.data_path or (legacy_path if legacy_path.is_file()
                                  else asset_directory("data_extractor") / feature_name)
    testset = GraphSmileDataset(data_path, args.dataset, "test", modalities="tav")
    targets = test_targets(testset)
    counts = Counter(group for _, group in targets.values())
    print(f"{args.dataset}: {len(targets)} test utterances, {counts['shift']} shift, "
          f"{counts['non-shift']} non-shift, {counts[FIRST_TURN]} first speaker turns excluded.",
          flush=True)

    rows = []
    for name, path in args.checkpoint:
        _, predictions = predict_checkpoint(Path(path), args.dataset, testset, args.batch_size, device)
        rows.extend(score_predictions(args.dataset, name, targets, predictions, testset.num_classes))
    for name, path in args.predictions:
        predictions = read_predictions(Path(path))
        rows.extend(score_predictions(args.dataset, name, targets, predictions, testset.num_classes))

    print(f"{'Model':<30} {'Group':<10} {'N':>7} {'Acc. (%)':>10} {'wF1 (%)':>10}")
    for row in rows:
        accuracy = "n/a" if row["accuracy_pct"] is None else f"{row['accuracy_pct']:.2f}"
        weighted_f1 = "n/a" if row["weighted_f1_pct"] is None else f"{row['weighted_f1_pct']:.2f}"
        print(f"{row['model']:<30} {row['group']:<10} {row['utterances']:>7} "
              f"{accuracy:>10} {weighted_f1:>10}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
