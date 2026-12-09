# SWAT_SWC_DL

SWAT-Informed Deep Learning Framework for Soil Water Prediction
Python scripts for a hybrid framework that uses hydrologic states and fluxes simulated by the Soil and Water Assessment Tool (SWAT) as inputs to LSTM, attention-enhanced LSTM, and Transformer models for predicting in situ soil water. The code accompanies:
> Maghsood, F.F., et al. SWAT-informed deep learning for soil water prediction. *Environmental Modelling & Software* (2026).
The workflow covers:
preparation of site-level input tables from SWAT outputs, rain gauges, and soil-water sensors;
source-site training with climate-only and climate + SWAT-hydrology inputs (input ablation);
transfer learning from the source site (Site 31) to seven target sites with 0–6 years of local data;
multi-site training on the pooled target sites.
---
Repository contents
Script	Step	Used for
`1_input_creator.py`	Builds the DL input workbook (one sheet per site)	All analyses
`2_Pre-train_Source.py`	Source-site training at Site 31 (5 architectures × 2 input blocks × 20 runs)	Figs. 5, 7, 12; Tables A.3, A.4, A.6
`3a_FT_Source_v1.py`	Transfer learning, version 1 
`3b_FT_Source_v2.py`	Transfer learning, version 2 Re-run for verification
`4_Multi_train.py`	Multi-site training on the seven target sites	
`requirements.txt`	Python packages	
Python 3.10 or later. Install the packages with:
```bash
pip install -r requirements.txt
```

Data
Large input files are archived on [Google Drive](https://drive.google.com/drive/folders/115dS2yAV6wopJEPYCzyvpkHjCuO7ipi4).

The folder contains the SWAT outputs (`Model22/output.hru`), the sensor file (`GALR_soilmoisture2020_F.csv`), the rain-gauge files, and the prepared input workbook (`output/1-Inputs_model22.xlsx`). The training scripts can be run directly from the prepared workbook.


Setting paths
Set the project folder before running:
`1_input_creator.py`, `2_Pre-train_Source.py`, `3b_FT_Source_v2.py`: edit `BASE_DIR` at the top of the script.
`3a_FT_Source_v1.py`, `4_Multi_train.py`: edit `base_dir` in `config.yaml` (plain YAML file in the repository root):
```yaml
base_dir: "/path/to/project"
```
---
Workflow
Run the scripts in this order:
```bash
python 1_input_creator.py
python 2_Pre-train_Source.py
python 3_FT-Source_version1.py
python 4_Multi_train.py
```
1. Input preparation (`1_input_creator.py`)
Reads the daily rain-gauge records and fills missing gauge days by regression on the most correlated gauges.
Aggregates the 30-min sensor records to daily means and averages the three depths (50, 200, and 300 mm) into the target `mois_avg`.
Extracts the daily SWAT outputs of the HRU matched to each sensor and merges them with the sensor data.
Writes one workbook, `output/1-Inputs_model22.xlsx`, with one sheet per site, plus a quality-control report.


2. Source-site training (`2_Pre-train_Source.py`)
Source site: Site 31. Splits: training 2003–2015, validation 2016, testing 2017–2019.
Input blocks: `Climate` (3 inputs) and `All` (3 climate inputs + 8 SWAT-derived variables + 2 seasonal encodings).
Architectures: `LSTM_baseline`, `LSTM_featureAttn`, `LSTM_temporalAttn`, `LSTM_feat+tempAttn`, `Transformer`.
20 runs per configuration (seeds 1–20). Min–max scaling is fit on the training years only; early stopping, learning-rate scheduling, and checkpoint selection use the 2016 validation year.
Outputs per block and model: checkpoints (`best_<model>_RunXXX.pt`), `scalers.json`, predictions and metrics (`pre_trained_<model>.xlsx`), and `timing_all_configs.csv`.
3. Transfer learning to target sites 
Pretrained checkpoints from step 2 are fine-tuned at each target site with k = 0 (zero-shot) to 6 years of local data ending in 2016 and evaluated on 2017–2019.
Version 1 — `3a_FT_Source_v1.py`:
the 2017–2019 test loss was also used during fine-tuning for learning-rate scheduling, early stopping, and selection of the final checkpoint;
one pretrained checkpoint is loaded per site, and the fine-tuned weights carry over from one k to the next;
the scaled target is clipped to [−1.5, 1.5].
Version 2 — `3b_FT_Source_v2.py`:
the last 20% (chronologically) of each k-year fine-tuning window is held out for validation and used for early stopping, learning-rate scheduling, and checkpoint selection;
every k starts from the same pretrained source-site checkpoint (`FT_MODES = ["independent"]`); a `"sequential"` option is also available;
the target is not clipped, metrics are computed against the raw observations, and the source-site scalers are read from `scalers.json`;
the script can run as a SLURM job array (one model per task) followed by `python 3b_FT_Source_v2.py combine`.
Comparison. Both versions give similar performance and the same conclusions.

5. Multi-site training (`4_Multi_train.py`)
Pools the seven target sites (Site 31 excluded). Splits per site: training 2008–2015, validation 2016, testing 2017–2019.
Sequences are built within each site and then concatenated, so no input window spans two sites.
Scaling is fit on the pooled training years; early stopping uses the 2016 validation year.
Reports pooled and per-site metrics, including the SWAT benchmark, for each of 20 runs.
---
Main settings
Setting	Value
Input window	10 days, predicting the following day
LSTM	2 layers, 64 hidden units, dropout 0.1
Transformer	d_model 64, 4 heads, 2 layers, FFN 256, prepended sequence token
Regression head	64 → 32 → 1, ReLU, dropout 0.2
Training	Adam, learning rate 0.001, batch 32, up to 100 epochs, patience 20, Smooth L1 loss
Fine-tuning	Adam, learning rate 0.0001, up to 100 epochs, patience 15; encoder frozen first, unfrozen after 5 epochs without improvement
Runs	20 per configuration (seeds 1–20)
Metrics
R, RMSE, MAE, NSE, KGE, and PBIAS = 100 × Σ(predicted − observed) / Σ(observed) (positive values indicate overestimation).
Contact
Maghsood — fa.maghsood@ufl.edu
