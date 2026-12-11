from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import model_config_from_dict
from .data_loader import Collator, to_device
from .graph import MODALITY_FEATURES
from .model import build_model


DATA_FILES = {
    "IEMOCAP": "iemocap_multi_features.pkl",
    "MELD": "meld_multi_features.pkl",
}


def asset_directory(name):
    root = Path(__file__).resolve().parents[1]
    directory = root / name
    parent = root.parent
    if not directory.is_dir() and all((parent / folder).is_dir() for folder in ("data_extractor", "checkpoint")):
        return parent / name
    return directory


@torch.inference_mode()
def predict_checkpoint(path, dataset, testset, batch_size, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["dataset"] != dataset:
        raise ValueError(f"{path}: checkpoint is for {saved['dataset']}, expected {dataset}")

    config = model_config_from_dict(saved["model_config"])
    feature_dims = {MODALITY_FEATURES[m]: testset.feature_dims[MODALITY_FEATURES[m]]
                    for m in config.modalities}
    if feature_dims != saved["feature_dims"] or testset.num_classes != saved["num_classes"]:
        raise ValueError(f"{path}: checkpoint feature dimensions or classes do not match the test set")
    saved_ids = saved.get("split_dialogue_ids", {}).get("test")
    if saved_ids is not None and set(map(str, saved_ids)) != set(map(str, testset.keys)):
        raise ValueError(f"{path}: checkpoint uses a different test split")

    model = build_model(config, feature_dims, testset.num_classes)
    model.load_state_dict(saved["model"], strict=True)
    model.to(device).eval()
    loader = DataLoader(testset, batch_size=batch_size,
                        collate_fn=Collator(config.local_window, modalities=config.modalities))
    training = saved.get("training_config", {})
    use_amp = (training.get("amp", False) and device.type == "cuda"
               and torch.cuda.is_bf16_supported())

    predictions = {}
    for batch in loader:
        inputs = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            predicted = model(inputs).argmax(dim=-1).cpu()
        for i, (dialogue_id, length) in enumerate(zip(batch["ids"], batch["mask"].sum(1).tolist())):
            gold = batch["label"][i, :length].tolist()
            for index, pair in enumerate(zip(gold, predicted[i, :length].tolist())):
                predictions[str(dialogue_id), index] = pair

    return {"seed": training.get("seed"), "epoch": saved.get("epoch")}, predictions
