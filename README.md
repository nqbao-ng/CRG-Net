# CRG-Net

CRG-Net predicts the emotion of each utterance from text, audio, visual features and the preceding dialogue. The main experiments use four conversational roles in order (different-speaker history, same-speaker history, adjacent turn and target), a selective state-space scan, and gated context updates followed by concatenation.

Run the commands from the `CRG-Net` repository root.

```bash
git clone https://github.com/nqbao-ng/CRG-Net.git
cd CRG-Net
```

## Setup

Use Python 3.12 or 3.13. Place the two feature files in `data_extractor/` as `iemocap_multi_features.pkl` and `meld_multi_features.pkl`. Place the six trained weights in `checkpoint/` using the names below. The feature files and trained weights are supplied separately from the source code.

On Linux, the GPU build requires an NVIDIA driver compatible with the CUDA 13.0 wheel.

```bash
python3.12 -m venv .venv-crg
source .venv-crg/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

On Windows, run these PowerShell commands with Python 3.12 or 3.13 to install the CPU build for inference or a short training check.

```powershell
python -m venv .venv-crg
.\.venv-crg\Scripts\Activate.ps1
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Reproduce the main report results

The commands pass the dataset-specific settings used in the report. Both datasets use five graph layers, batch size 16, intra-modality history, adjacency from the layer input, standard cross-entropy and gradient clipping at `1.0`.

| Dataset | Seeds | Window | Hidden size | Epochs | Learning rate | Weight decay | Dropout | Validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| IEMOCAP | 2026, 2030, 4829 | 13 | 256 | 100 | `1e-5` | `1e-4` | 0.2 | First 12 dialogue IDs from the official training list |
| MELD | 2026, 2002, 2025 | 14 | 128 | 60 | `3e-5` | `1e-3` | 0.4 | Official development split |

### Linux

```bash
for seed in 2026 2030 4829; do
  python run.py --dataset IEMOCAP --seed "$seed" --device cuda \
    --data_path data_extractor/iemocap_multi_features.pkl \
    --hidden 256 --local_window 13 --epochs 100 --lr 1e-5 --weight_decay 1e-4 --dropout 0.2 --validation_split ratio \
    --graph_layers 5 --attention_history_scope intra --attention_adjacent_source input \
    --max_grad_norm 1.0 \
    --out_dir "checkpoint/retrain/IEMOCAP_seed${seed}" || break
done

for seed in 2026 2002 2025; do
  python run.py --dataset MELD --seed "$seed" --device cuda \
    --data_path data_extractor/meld_multi_features.pkl \
    --hidden 128 --local_window 14 --epochs 60 --lr 3e-5 --weight_decay 1e-3 --dropout 0.4 --validation_split native \
    --graph_layers 5 --attention_history_scope intra --attention_adjacent_source input \
    --max_grad_norm 1.0 \
    --out_dir "checkpoint/retrain/MELD_seed${seed}" || break
done
```

### Windows PowerShell

```powershell
foreach ($seed in 2026, 2030, 4829) {
    python run.py --dataset IEMOCAP --seed $seed --device cuda `
        --data_path data_extractor/iemocap_multi_features.pkl `
        --hidden 256 --local_window 13 --epochs 100 --lr 1e-5 --weight_decay 1e-4 --dropout 0.2 --validation_split ratio `
        --graph_layers 5 --attention_history_scope intra --attention_adjacent_source input `
        --max_grad_norm 1.0 `
        --out_dir "checkpoint/retrain/IEMOCAP_seed${seed}"
    if ($LASTEXITCODE -ne 0) { break }
}

foreach ($seed in 2026, 2002, 2025) {
    python run.py --dataset MELD --seed $seed --device cuda `
        --data_path data_extractor/meld_multi_features.pkl `
        --hidden 128 --local_window 14 --epochs 60 --lr 3e-5 --weight_decay 1e-3 --dropout 0.4 --validation_split native `
        --graph_layers 5 --attention_history_scope intra --attention_adjacent_source input `
        --max_grad_norm 1.0 `
        --out_dir "checkpoint/retrain/MELD_seed${seed}"
    if ($LASTEXITCODE -ne 0) { break }
}
```

Use the CUDA build for `--device cuda`. To check the training command on CPU, use `--device cpu --epochs 1 --limit_dialogs 2` and a fresh output directory.

Each training directory contains `best_val.pt`, chosen by validation weighted F1, and `results.json`, which includes `test_at_best_validation`. Use a fresh `--out_dir` for each new run. The archived experiments used one Tesla T4 for IEMOCAP and two for MELD. Add `--multi_gpu` to the MELD command on a matching two-GPU setup. Retraining results can vary with the source revision, hardware and PyTorch version.

## Run inference

`infer.py` loads the saved architecture from each checkpoint and evaluates the official test split. It uses `checkpoint/` and `data_extractor/` by default and selects CUDA when available. Each command prints accuracy, weighted F1 and Macro-F1 per checkpoint, followed by the mean and sample standard deviation when it evaluates all three.

| Dataset | `checkpoint01.pt` | `checkpoint02.pt` | `checkpoint03.pt` |
| --- | ---: | ---: | ---: |
| IEMOCAP | 2026 | 2030 | 4829 |
| MELD | 2026 | 2002 | 2025 |

The files are prefixed by the dataset name, for example `IEMOCAP_checkpoint01.pt`.

```bash
python infer.py --dataset IEMOCAP
python infer.py --dataset MELD
```

To evaluate a single checkpoint and export its utterance predictions, pass `--checkpoint` and `--output-dir`. Omit `--checkpoint` to export all three checkpoints for the dataset.

```bash
python infer.py --dataset IEMOCAP --checkpoint checkpoint/IEMOCAP_checkpoint01.pt --output-dir outputs/crg_predictions
```

The JSON contains the dialogue ID, zero-based utterance index, and gold and predicted emotion IDs and labels. Use `--data-path` when the feature pickle is stored elsewhere. `--checkpoint` also accepts a `best_val.pt` from a new training run. `--device cpu` forces CPU inference and `--batch-size` sets the number of dialogues per batch.

The supplied checkpoints yield these mean test scores.

| Dataset | Accuracy (%) | Weighted F1 (%) | Macro-F1 (%) |
| --- | ---: | ---: | ---: |
| IEMOCAP | 70.08 | 70.12 | 68.50 |
| MELD | 66.65 | 65.82 | 49.71 |

## Other experiments

`python run.py --help` lists the training and ablation flags, including modality selection, `--graph_gate off`, and `--no_selective_scan`.
