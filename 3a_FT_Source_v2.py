# ============================================================
# Transfer learning: models pre-trained at the source site (Site 31,
# 2_Pre-train_Source.py) are fine-tuned at each target site with
# k = 0 (zero-shot) ... 6 years of local data, and tested on 2017-2019.
#
# /blue/..../Model50/3_FT_Source.py
#
# Run all jobs in one go:      python 3_FT_Source.py
# Or as a SLURM job array:     one (feature block x model) per task
# Combine results afterwards:  python 3_FT_Source.py combine
# ============================================================

import os, sys, json, math, random, time
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", message="enable_nested_tensor")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ============================================================
# 1. USER SETTINGS
# ============================================================
BASE_DIR = r"/blue/..../Model50/SWAT_DL"
os.chdir(BASE_DIR)

scenario_name = "output"
model_tag     = "model22"
step          = "s10"
runs_tag      = "R20"
RUN_TYPE      = "single"

FILE_PATH      = os.path.join(BASE_DIR, scenario_name, f"1-Inputs_{model_tag}.xlsx")
SITE_TRAIN     = f"DL_In_site31_Hru_116_{scenario_name}"                       # source site
PRETRAIN_DIR   = os.path.join(BASE_DIR, f"1_Train_{RUN_TYPE}_{step}_{model_tag}_{runs_tag}")
FT_OUTPUT_ROOT = os.path.join(BASE_DIR, f"3_FT_{RUN_TYPE}_{step}_{model_tag}_{runs_tag}")

TARGET_SITES = [
    f"DL_In_site22_Hru_494_{scenario_name}",
    f"DL_In_site27_Hru_276_{scenario_name}",
    f"DL_In_site30_Hru_107_{scenario_name}",
    f"DL_In_site32_Hru_158_{scenario_name}",
    f"DL_In_site43_Hru_38_{scenario_name}",
    f"DL_In_site62_Hru_338_{scenario_name}",
    f"DL_In_site64_Hru_370_{scenario_name}",
]

# Which pre-trained models to fine-tune (the article reports transfer learning for the
# climate + SWAT-hydrology block "All"; add "Climate"/"Climate_Season" for the input ablation
# and uncomment them in FEATURE_BLOCKS below).
BLOCKS_TO_RUN = ["All"]
MODELS_TO_RUN = ["LSTM_baseline", "LSTM_featureAttn", "LSTM_temporalAttn",
                 "LSTM_feat+tempAttn", "Transformer"]
RUN_IDS       = None      # None = every checkpoint found (Run001..Run020), or e.g. [1, 2, 3]

# Must match 2_Pre-train_Source.py
SPLITS = {
    "train": ("2003-01-01", "2015-12-31"),
    "val":   ("2016-01-01", "2016-12-31"),
    "test":  ("2017-01-01", "2019-12-31"),
}
TIMESTEP    = 10
BATCH_SIZE  = 32
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
DROPOUT     = 0.1
TARGET_COL  = "mois_avg"
SWAT_SWC_COL = "VSM2mm/mm"      # SWAT benchmark
RAIN_SOURCE_COL = "PRECIPmm"    # only used if a sheet has no 'Rain' column
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEATURE_BLOCKS = {
    "All": ['Rain', 'SOLARMJ/m2', 'TMP_MXdgC',
            'ETmm', 'PERCmm', 'GW_RCHGmm', 'SURQ_GENmm', 'LATQGENmm',
            'DAILYCN', 'SOL_TMPdgCS', 'LAI', 'doy_sin', 'doy_cos'],
    #"Climate":        ['Rain', 'SOLARMJ/m2', 'TMP_MXdgC'],
}

# ---- Fine-tuning settings
YEARS_OPTIONS    = [0, 1, 2, 3, 4, 5, 6]   # k: years of target-site data (0 = zero-shot)
FT_END           = "2016-12-31"            # fine-tuning data = the k years ending here
FT_VAL_FRACTION  = 0.2     # last 20% (chronological) of the k-year window = validation for early stopping
FT_LR            = 1e-4
FT_WD            = 1e-6
FT_PATIENCE      = 15
FT_EPOCHS        = 100
FT_HEAD_ONLY     = True    # start with the backbone frozen ...
FT_PROG_UNFREEZE = True    # ... and unfreeze it after 5 epochs without improvement
FT_SEED          = 123
CLIP_Y           = False   # True = clip the scaled target to [-1.5, 1.5] during fine-tuning (old behaviour)

# Two fine-tuning designs (both use the same validation rule; 2017-2019 is never used for training or stopping):
#   "independent": every k starts from the pre-trained model
#                  -> how much local data does a new site need?
#   "sequential" : k starts from the model fine-tuned at k-1 (weights carry over; the backbone
#                  is re-frozen at the start of each k) -> does updating the model keep helping?
FT_MODES          = ["sequential","independent"]   # each k starts from the same pre-trained source checkpoint (as described in the article)
SEQUENTIAL_BLOCKS = ["All"]   # run "sequential" only for these blocks (None = all blocks) to save GPU time

# ============================================================
# 2. Models (identical to 2_Pre-train_Source.py; checkpoints load with strict=True)
# ============================================================
class BaseHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size // 2), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(hidden_size // 2, 1))
    def forward(self, x): return self.head(x)

class TemporalAttention(nn.Module):
    def __init__(self, hidden_size, temperature=0.5):
        super().__init__()
        self.W_h = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)
        self.temperature = temperature
    def forward(self, H):
        attn_t = torch.softmax(self.v(torch.tanh(self.W_h(H))) / self.temperature, dim=1)
        return (attn_t * H).sum(dim=1), attn_t.squeeze(-1)

class FeatureAttentionGate(nn.Module):
    def __init__(self, num_features, reduction=4, sigmoid_tau=0.7):
        super().__init__()
        r = max(1, num_features // reduction)
        self.fc1 = nn.Sequential(nn.Linear(num_features, r), nn.BatchNorm1d(r), nn.ReLU())
        self.fc2 = nn.Linear(r, num_features)
        self.sigmoid_tau = sigmoid_tau
    def forward(self, x):
        w = torch.sigmoid(self.fc2(self.fc1(x.mean(dim=1))) / self.sigmoid_tau)
        return x * w.unsqueeze(1), w

class LSTMPlain(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout_rate):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout_rate if num_layers > 1 else 0.0)
        self.proj = BaseHead(hidden_size)
    def forward(self, x, return_attn=False):
        H, _ = self.lstm(x); y = self.proj(H[:, -1, :])
        return (y, None, None) if return_attn else y

class LSTM_TemporalOnly(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout_rate):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout_rate if num_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden_size); self.pre_attn_dropout = nn.Dropout(0.1)
        self.tattn = TemporalAttention(hidden_size, temperature=0.5)
        self.proj = BaseHead(hidden_size)
    def forward(self, x, return_attn=False):
        H, _ = self.lstm(x); H = self.pre_attn_dropout(self.norm(H))
        ctx, attn_t = self.tattn(H); y = self.proj(ctx)
        return (y, attn_t, None) if return_attn else y

class LSTM_FeatureOnly(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout_rate):
        super().__init__()
        self.fgate = FeatureAttentionGate(input_size, sigmoid_tau=0.7)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout_rate if num_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden_size); self.proj = BaseHead(hidden_size)
    def forward(self, x, return_attn=False):
        x, feat_w = self.fgate(x); H, _ = self.lstm(x); y = self.proj(self.norm(H)[:, -1, :])
        return (y, None, feat_w) if return_attn else y

class LSTM_FeatureAndTemporal(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout_rate):
        super().__init__()
        self.fgate = FeatureAttentionGate(input_size, sigmoid_tau=0.7)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                            dropout=dropout_rate if num_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden_size); self.pre_attn_dropout = nn.Dropout(0.1)
        self.tattn = TemporalAttention(hidden_size, temperature=0.5)
        self.proj = BaseHead(hidden_size)
    def forward(self, x, return_attn=False):
        x, feat_w = self.fgate(x); H, _ = self.lstm(x)
        ctx, attn_t = self.tattn(self.pre_attn_dropout(self.norm(H))); y = self.proj(ctx)
        return (y, attn_t, feat_w) if return_attn else y

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term); pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1), :]

class TransformerRegressor(nn.Module):
    def __init__(self, input_dim, seq_len, d_model=64, n_heads=4, n_layers=2, d_ff=256,
                 dropout=0.1, use_cls=True):
        super().__init__()
        self.use_cls = use_cls; self.seq_len = seq_len
        self.input_proj = nn.Linear(input_dim, d_model); self.dropout_in = nn.Dropout(dropout)
        self.pos_enc = PositionalEncoding(d_model, seq_len + (1 if use_cls else 0))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
                                           dropout=dropout, batch_first=True, activation="gelu",
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        if use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.head = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(d_model // 2, 1))
    def forward(self, x, return_attn=False):
        x = self.dropout_in(self.input_proj(x))
        if self.use_cls:
            x = torch.cat([self.cls_token.expand(x.size(0), 1, -1), x], dim=1)
        z = self.encoder(self.pos_enc(x))
        out = self.head(z[:, 0, :] if self.use_cls else z.mean(dim=1))
        return (out, None, None) if return_attn else out

MODELS = {
    "LSTM_baseline":      LSTMPlain,
    "LSTM_temporalAttn":  LSTM_TemporalOnly,
    "LSTM_featureAttn":   LSTM_FeatureOnly,
    "LSTM_feat+tempAttn": LSTM_FeatureAndTemporal,
    "Transformer": lambda input_size, hidden_size, num_layers, dropout_rate:
        TransformerRegressor(input_dim=input_size, seq_len=TIMESTEP, d_model=HIDDEN_SIZE,
                             n_heads=4, n_layers=NUM_LAYERS, d_ff=4 * HIDDEN_SIZE,
                             dropout=DROPOUT, use_cls=True),
}

def backbone_params(model):
    """Parameters frozen during head-only fine-tuning."""
    if isinstance(model, TransformerRegressor):
        return list(model.encoder.parameters()) + list(model.input_proj.parameters())
    return list(model.lstm.parameters())

# ============================================================
# 3. Helpers
# ============================================================
def set_global_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)

def make_loader(X, y, shuffle, seed):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    g = torch.Generator(); g.manual_seed(int(seed))
    drop_last = bool(shuffle and len(X) % BATCH_SIZE == 1)   # BatchNorm cannot train on 1 sample
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0,
                      worker_init_fn=_seed_worker, generator=g, drop_last=drop_last)

def load_scalers(variant_dir, cols):
    """Scalers saved by 2_Pre-train_Source.py (fit on the source-site training years)."""
    p = Path(variant_dir) / "scalers.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - rerun 2_Pre-train_Source.py (it now saves the scalers).")
    s = json.loads(p.read_text())
    if s["features"] != list(cols):
        raise ValueError(f"Feature mismatch: pre-training used {s['features']}, fine-tuning uses {cols}")
    return (pd.Series(s["X_min"], index=cols), pd.Series(s["X_max"], index=cols), s["y_min"], s["y_max"])

_SITE_CACHE = {}
def load_site(sheet):
    """Read one site sheet once (cached); add Rain if missing and seasonal features."""
    if sheet not in _SITE_CACHE:
        df = pd.read_excel(FILE_PATH, sheet_name=sheet)
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        if "Rain" not in df.columns:
            df["Rain"] = df[RAIN_SOURCE_COL]
        doy = df["Date"].dt.dayofyear
        df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        _SITE_CACHE[sheet] = df
    return _SITE_CACHE[sheet]

def scale(df, cols, X_min, X_max, y_min, y_max):
    eps = 1e-12
    X = (2 * (df[cols] - X_min) / (X_max - X_min + eps) - 1).clip(-1.5, 1.5)
    y = 2 * (df[[TARGET_COL]] - y_min) / (y_max - y_min + eps) - 1
    if CLIP_Y:
        y = y.clip(-1.5, 1.5)
    return X.values.astype(np.float32), y.values.astype(np.float32)

def inverse_y(z, y_min, y_max):
    return (z + 1.0) * (y_max - y_min) / 2.0 + y_min

def sequences(X, y, target_mask):
    """Windows X[t-T:t] -> y[t] for target days t in target_mask; windows with
    any missing input or a missing target are skipped. Returns X, y, t-indices."""
    idx = [t for t in np.flatnonzero(target_mask) if t >= TIMESTEP
           and np.isfinite(X[t - TIMESTEP:t]).all() and np.isfinite(y[t]).all()]
    idx = np.array(idx, dtype=int)
    Xs = np.stack([X[t - TIMESTEP:t] for t in idx]) if len(idx) else np.empty((0, TIMESTEP, X.shape[1]), np.float32)
    ys = y[idx].reshape(-1, 1) if len(idx) else np.empty((0, 1), np.float32)
    return Xs.astype(np.float32), ys.astype(np.float32), idx

def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float).ravel(); y_pred = np.asarray(y_pred, float).ravel()
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) < 2:
        return {k: np.nan for k in ["R", "RMSE", "MAE", "R2", "NSE", "PBIAS", "KGE"]}
    r = np.corrcoef(y_true, y_pred)[0, 1]
    alpha = np.std(y_pred) / np.std(y_true) if np.std(y_true) else np.nan
    beta = np.mean(y_pred) / np.mean(y_true) if np.mean(y_true) else np.nan
    return {"R": r,
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred),
            "NSE": 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2),
            "PBIAS": 100 * np.sum(y_pred - y_true) / np.sum(y_true),
            "KGE": 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)}

def predict(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X).to(DEVICE)).cpu().numpy()

def val_loss(model, loader, criterion):
    model.eval(); v, n = 0.0, 0
    with torch.no_grad():
        for xb, yb in loader:
            v += criterion(model(xb.to(DEVICE)), yb.to(DEVICE)).item(); n += 1
    return v / max(1, n)

# ============================================================
# 4. Fine-tuning at one site for every k
# ============================================================
def finetune_site(model_name, block, cols, ckpt_path, site, scalers, rid):
    X_min, X_max, y_min, y_max = scalers
    df = load_site(site)
    X, y = scale(df, cols, X_min, X_max, y_min, y_max)

    te_mask = ((df["Date"] >= SPLITS["test"][0]) & (df["Date"] <= SPLITS["test"][1])).to_numpy()
    Xte, _, ite = sequences(X, y, te_mask)
    obs_te = df[TARGET_COL].to_numpy()[ite]                 # raw observed (not clipped)
    swat_te = df[SWAT_SWC_COL].to_numpy()[ite]
    out_dir = Path(FT_OUTPUT_ROOT) / block / model_name / site / f"Run{rid}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    criterion = nn.SmoothL1Loss(beta=1.0)
    modes = [m for m in FT_MODES
             if m == "independent" or SEQUENTIAL_BLOCKS is None or block in SEQUENTIAL_BLOCKS]
    for mode in modes:
        model = None
        for years in YEARS_OPTIONS:
            if mode == "independent" or model is None:
                # fresh pre-trained model
                model = MODELS[model_name](input_size=len(cols), hidden_size=HIDDEN_SIZE,
                                           num_layers=NUM_LAYERS, dropout_rate=DROPOUT).to(DEVICE)
                model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE), strict=True)
            # sequential: keep the model from the previous k, but reset trainability
            for p in model.parameters(): p.requires_grad = True
            set_global_seed(FT_SEED)   # same random state for every k and both modes

            # k-year fine-tuning window ending FT_END; last FT_VAL_FRACTION = validation
            n_tr = n_va = epochs = 0; best_epoch = np.nan; t0 = time.perf_counter()
            if years > 0:
                start = pd.Timestamp(FT_END) - pd.DateOffset(years=years) + pd.Timedelta(days=1)
                ft_mask = ((df["Date"] >= start) & (df["Date"] <= FT_END)).to_numpy()
                Xft, yft, ift = sequences(X, y, ft_mask)
                n_val = int(round(len(ift) * FT_VAL_FRACTION))
                Xtr_, ytr_, Xva_, yva_ = Xft[:len(ift) - n_val], yft[:len(ift) - n_val], Xft[len(ift) - n_val:], yft[len(ift) - n_val:]
                n_tr, n_va = len(Xtr_), len(Xva_)

                if n_tr >= 2 * BATCH_SIZE and n_va >= 1:
                    if FT_HEAD_ONLY:
                        for p in backbone_params(model): p.requires_grad = False
                    tr_loader = make_loader(Xtr_, ytr_, shuffle=True, seed=999 + years)
                    va_loader = make_loader(Xva_, yva_, shuffle=False, seed=1234)

                    def new_opt():
                        opt = Adam([p for p in model.parameters() if p.requires_grad], lr=FT_LR, weight_decay=FT_WD)
                        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                                         patience=5, cooldown=3, min_lr=1e-5)
                        return opt, sch
                    optimizer, scheduler = new_opt()
                    best_v = val_loss(model, va_loader, criterion)       # epoch 0 = pre-trained model
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_epoch, wait, ema, unfrozen = 0, 0, None, not FT_HEAD_ONLY

                    for epoch in range(1, FT_EPOCHS + 1):
                        model.train()
                        for xb, yb in tr_loader:
                            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                            optimizer.zero_grad()
                            loss = criterion(model(xb), yb)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                        v = val_loss(model, va_loader, criterion)
                        ema = v if ema is None else 0.2 * v + 0.8 * ema
                        scheduler.step(ema)
                        epochs = epoch
                        if v < best_v:
                            best_v, best_epoch, wait = v, epoch, 0
                            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
                        else:
                            wait += 1
                            if FT_PROG_UNFREEZE and not unfrozen and wait == 5:
                                for p in backbone_params(model): p.requires_grad = True
                                optimizer, scheduler = new_opt()
                                unfrozen = True
                            if wait >= FT_PATIENCE:
                                break
                    model.load_state_dict(best_state)
                else:
                    print(f"    [{site}] k={years}: only {n_tr} training sequences -> evaluated without fine-tuning")
            ft_sec = time.perf_counter() - t0

            pred_te = inverse_y(predict(model, Xte), y_min, y_max).ravel() if len(Xte) else np.array([])
            res = compute_metrics(obs_te, pred_te)
            rows.append({"Mode": mode, "Block": block, "Model": model_name, "Site": site, "Run": rid, "Years": years,
                         "N_finetune": n_tr, "N_val": n_va, "N_test": len(ite),
                         "Epochs_run": epochs, "Best_epoch": best_epoch,
                         "Finetune_time_s": round(ft_sec, 2), **res})
            pd.DataFrame({"Date": df["Date"].to_numpy()[ite], "Observed": obs_te,
                          f"SWAT_{SWAT_SWC_COL}": swat_te, "Predicted": pred_te}
                         ).to_csv(out_dir / f"preds_{mode}_years{years}.csv", index=False)
    return rows

def swat_benchmark(site):
    """SWAT-only metrics on the target-site test days (same days the DL models are scored on)."""
    df = load_site(site)
    te = (df["Date"] >= SPLITS["test"][0]) & (df["Date"] <= SPLITS["test"][1])
    d = df[te & df[TARGET_COL].notna() & df[SWAT_SWC_COL].notna()]
    d = d[d.index >= TIMESTEP]
    return {"Site": site, "N_test": len(d), **compute_metrics(d[TARGET_COL], d[SWAT_SWC_COL])}

# ============================================================
# 5. Jobs
# ============================================================
def find_checkpoints(block, model_name):
    sel = Path(PRETRAIN_DIR) / block / model_name / "selected_pretrained_custom"
    if not sel.exists():
        sel = Path(PRETRAIN_DIR) / block / model_name
    ckpts = {p.stem.split("_Run")[-1]: p for p in sorted(sel.glob(f"best_{model_name}_Run*.pt"))}
    if RUN_IDS is not None:
        ckpts = {k: v for k, v in ckpts.items() if int(k) in RUN_IDS}
    return ckpts

def run_job(block, model_name):
    cols = FEATURE_BLOCKS[block]
    variant_dir = Path(PRETRAIN_DIR) / block / model_name
    ckpts = find_checkpoints(block, model_name)
    if not ckpts:
        print(f"[FT] No checkpoints for {block}/{model_name} in {variant_dir} - skipped")
        return
    scalers = load_scalers(variant_dir, cols)
    print(f"\n[FT] {block} / {model_name}: {len(ckpts)} checkpoints x {len(TARGET_SITES)} sites "
          f"x k={YEARS_OPTIONS} | features: {cols}", flush=True)

    rows, t0 = [], time.perf_counter()
    for rid, ckpt in ckpts.items():
        for site in TARGET_SITES:
            rows += finetune_site(model_name, block, cols, str(ckpt), site, scalers, rid)
        print(f"  Run {rid} done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    out = Path(FT_OUTPUT_ROOT) / f"ft_metrics_{block}_{model_name}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[FT] Saved {out}")

def combine():
    """Merge all per-job metric files into one table + summary (median over runs)."""
    files = sorted(Path(FT_OUTPUT_ROOT).glob("ft_metrics_*.csv"))
    files = [f for f in files if f.name != "ft_metrics_ALL.csv"]
    allm = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    allm.to_csv(Path(FT_OUTPUT_ROOT) / "ft_metrics_ALL.csv", index=False)
    summ = (allm.groupby(["Mode", "Block", "Model", "Site", "Years"])[["KGE", "NSE", "MAE", "RMSE", "PBIAS", "R"]]
            .median().reset_index())
    swat = pd.DataFrame([swat_benchmark(s) for s in TARGET_SITES])
    timing = (allm.groupby(["Mode", "Block", "Model", "Years"])["Finetune_time_s"]
              .agg(["mean", "median", "sum"]).reset_index())
    with pd.ExcelWriter(Path(FT_OUTPUT_ROOT) / "ft_summary.xlsx", engine="openpyxl") as w:
        summ.to_excel(w, sheet_name="Median_over_runs", index=False)
        swat.to_excel(w, sheet_name="SWAT_benchmark_test", index=False)
        timing.to_excel(w, sheet_name="Finetune_time", index=False)
    print(f"Combined {len(files)} files ({len(allm)} rows) → {FT_OUTPUT_ROOT}/ft_metrics_ALL.csv, ft_summary.xlsx")

# ============================================================
# 6. Main
# ============================================================
if __name__ == "__main__":
    os.makedirs(FT_OUTPUT_ROOT, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "combine":
        combine(); sys.exit()

    print("Device:", DEVICE, "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU")
    for p in [FILE_PATH, PRETRAIN_DIR]:
        if not os.path.exists(p):
            sys.exit(f"Not found: {p}")

    jobs = [(b, m) for b in BLOCKS_TO_RUN for m in MODELS_TO_RUN]
    task = os.environ.get("SLURM_ARRAY_TASK_ID")
    if task is not None:                       # job array: one (block, model) per task
        jobs = [jobs[int(task)]]
        print(f"Array task {task}: {jobs[0]}")
    for block, model_name in jobs:
        run_job(block, model_name)
    if task is None:
        combine()
