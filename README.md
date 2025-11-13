## SEAL-artifact
Official scripts and configuration to run three workflows:
- SEAL (Selective Editing via Alignment Learning) using `general.sh`
- IF / SFP (indirect watermark baselines) using `general_iwm.sh`
- Fingerprint methods using `general_fp.sh`


## Environment Setup

### Requirements
At least one NVIDIA GPU with sufficient VRAM (>= 40GB recommended; 80GB for fastest runs).

- python==3.9.x
- torch==2.0.0
- tokenizers==0.21.0
- torchaudio==2.0.0
- torchvision==0.15.0
- transformers==4.49.0
- datasets==1.18.0
- nltk==3.6.5
- numpy==1.22.4
- pandas==2.2.3
- scipy==1.13.1
- scikit-learn==1.6.1
- matplotlib==3.5.1

Install with:

```bash
pip install -r requirements.txt
```


## Configuration
Global paths and directories are set in `globals.yml`:
- `RESULTS_DIR`: results output root (default: `results`)
- `DATA_DIR`, `STATS_DIR`, `P_DIR`, `KV_DIR`: data and cache locations
- `HPARAMS_DIR`: hyperparameter files directory (default: `hparams`)


## Usage
You can run one of the three provided scripts depending on the method you want to evaluate.

### 1) SEAL (general.sh)
Edit and run `general.sh`. Key parameters:
- `alg_name`: SEAL
- `model_name`: base model, e.g. `NousResearch/Llama-2-7b-hf` (defaults shown in the script)
- `hparams_fname`: choose from `hparams/` (e.g., `LLAMA2-7B_eval_wm_black.json`)
- `ds_name` / `dir_name`: dataset identifier (default: `counterfact`)
- `out_name`: output experiment name (e.g., `llama2-wm`)
- `dataset_size_limit`: number of editing tasks to evaluate (default: 10000)
- `cache_id`: cache selector for KV reuse (string id, default: "0")
- `num_bits`: watermark bit-length (e.g., 64)
- `v_lr`: learning rate for SEAL v-optimization (e.g., 0.5)

The script calls:
```bash
python3 -m experiments.evaluate \
  --alg_name $alg_name \
  --model_name $model_name \
  --hparams_fname $hparams_fname \
  --ds_name $ds_name \
  --dir_name $dir_name \
  --out_name $out_name \
  --dataset_size_limit $dataset_size_limit \
  --cache_id $cache_id \
  --num_bits $num_bits \
  --v_lr $v_lr
```

Run:
```bash
bash general.sh
```


### 2) IF / SFP (general_iwm.sh)
Set `alg_name` to `IF` (default) or `SFP`. Key parameters:
- `model_name`: base model (e.g., `NousResearch/Llama-2-7b-hf`)
- `hparams_fname`: e.g., `eval_iwm_sft.json`
- `ds_name` / `dir_name`: choose consistent pair, e.g.:
  - `counterfact_if` for IF
  - `counterfact_sfp` for SFP
- `out_name`: output experiment name (e.g., `llama2-iwm-sft`)

The script calls:
```bash
python3 -m experiments.evaluate_iwm \
  --alg_name $alg_name \
  --model_name $model_name \
  --hparams_fname $hparams_fname \
  --ds_name $ds_name \
  --dir_name $dir_name \
  --out_name $out_name
```

Run:
```bash
bash general_iwm.sh
```


### 3) Fingerprint methods (general_fp.sh)
Evaluates multiple fingerprint methods in a loop. Key parameters:
- `alg_name`: WME
- `model_name`: base model (e.g., `NousResearch/Llama-2-7b-hf`)
- `hparams_fname`: e.g., `LLAMA2-7B_eval_fp.json`
- `ds_name` / `dir_name`: dataset identifier (e.g., `counterfact`)
- `out_name`: output experiment name (e.g., `llama2-fp`)
- `fingerprint_methods`: array, default includes
  `["gradient", "huref", "llmmap", "pdf", "met", "sef", "reef", "trap"]`

The script iterates:
```bash
python3 -m experiments.evaluate_fingerprint \
  --alg_name $alg_name \
  --model_name $model_name \
  --hparams_fname $hparams_fname \
  --dir_name $dir_name \
  --out_name $out_name \
  --fingerprint_method $fingerprint_method
```

Run:
```bash
bash general_fp.sh
```

## Output
- Results are saved under `results/` (configurable via `globals.yml`), typically in a subfolder named with your `out_name`.
- For fingerprint runs, each `fingerprint_method` produces its own sub-result under the chosen `out_name`.


## Tips
- Adjust `dataset_size_limit` for quicker sanity checks (e.g., 100 or 1000).
- Ensure `hparams_fname` matches the chosen `model_name`.
- If you maintain multiple caches, use unique `cache_id` values to avoid collisions.
- Models like LLaMA-2-7B can still require substantial VRAM for editing; prefer larger GPUs for speed/stability.


## Quick Start
1) Choose a workflow and edit the corresponding script.
2) Run it:
```bash
bash general.sh          # SEAL
```

or

```bash
bash general_iwm.sh      # IF or SFP
```

or

```bash
bash general_fp.sh       # Fingerprint methods
```
3) Inspect results under `results/`.