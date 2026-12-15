# ============================================================
# CELL 1 — DATA LOADING
# ============================================================

get_ipython().getoutput("pip install pandas librosa tqdm soundfile sentencepiece -q")

import os
import numpy as np
import pandas as pd

IEMOCAP_STRESS_MAP = {
    'ang': 1, 'fru': 1, 'fea': 1, 'dis': 1,   # stressed
    'neu': 0, 'hap': 0, 'exc': 0, 'sur': 0, 'sad': 0,  # not stressed
    'xxx': None
}

IEMOCAP_PATH = "/kaggle/input/datasets/dejolilandry/iemocapfullrelease/IEMOCAP_full_release"

iemocap_data = []
for session in range(1, 6):
    emo_path   = os.path.join(IEMOCAP_PATH, f"Session{session}/dialog/EmoEvaluation")
    wav_path   = os.path.join(IEMOCAP_PATH, f"Session{session}/sentences/wav")
    trans_path = os.path.join(IEMOCAP_PATH, f"Session{session}/dialog/transcriptions")

    for file in os.listdir(emo_path):
        if not file.endswith(".txt"):
            continue
        with open(os.path.join(emo_path, file)) as f:
            lines = f.readlines()

        for line in lines:
            if not line.startswith("["):
                continue
            parts      = line.split("\t")
            utt_id     = parts[1]
            raw_emo    = parts[2].strip()
            stress_lbl = IEMOCAP_STRESS_MAP.get(raw_emo, None)
            if stress_lbl is None:
                continue

            wav_file = os.path.join(wav_path, utt_id.rsplit("_", 1)[0], utt_id + ".wav")
            if not os.path.exists(wav_file):
                continue

            transcript = ""
            trans_file = os.path.join(trans_path, file)
            if os.path.exists(trans_file):
                with open(trans_file) as tf:
                    for l in tf:
                        if utt_id in l:
                            transcript = l.split(":")[-1].strip()
                            break

            iemocap_data.append({
                "audio_path":   wav_file,
                "text":         transcript if transcript else "unknown",
                "stress":       stress_lbl,
                "orig_emotion": raw_emo
            })

df = pd.DataFrame(iemocap_data).dropna().drop_duplicates().reset_index(drop=True)

stressed     = (df["stress"] == 1).sum()
not_stressed = (df["stress"] == 0).sum()
total        = len(df)
print(f"Total samples    : {total}")
print(f"  Stressed    (1): {stressed}  ({100*stressed/total:.1f}%)")
print(f"  NotStressed (0): {not_stressed}  ({100*not_stressed/total:.1f}%)")
print(df.head())


# ============================================================
# CELL 2 — PREPROCESSING  (memory-efficient feature caching)
# Extracts features with each model separately, saves to disk,
# then deletes the model before loading the next one.
# GPU memory peak: ~3 GB (vs 14+ GB loading both at once)
# ============================================================

get_ipython().getoutput("pip install transformers soundfile -q")

import os, shutil, gc
import numpy as np
import torch
import librosa
from tqdm import tqdm
from transformers import (Wav2Vec2Model, Wav2Vec2Processor,
                          RobertaModel, RobertaTokenizer)

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SR        = 16000
MAX_AUDIO = 80000   # 5 seconds
CHUNK     = 64
CACHE_DIR = "feature_cache"

if os.path.exists(CACHE_DIR):
    shutil.rmtree(CACHE_DIR)
os.makedirs(CACHE_DIR)

texts       = df["text"].tolist()
audio_paths = df["audio_path"].tolist()
raw_labels  = df["stress"].values.astype(np.int64)

print(f"Device: {device}")
print(f"Samples to process: {len(df)}")


# ─────────────────────────────────────────────────────────────
# STEP 1 — wav2vec2: raw audio → mean-pooled 768-d vector
#          Model is deleted immediately after extraction
# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 1/2 — wav2vec2 audio features")
print("="*55)

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
w2v       = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device)
w2v.feature_extractor._freeze_parameters()
w2v.eval()

mem_before = torch.cuda.memory_allocated() / 1e9
print(f"GPU memory after loading wav2vec2: {mem_before:.2f} GB")

audio_feats = []
failed      = 0

for i in tqdm(range(0, len(df), CHUNK), desc="wav2vec2 batches"):
    batch_waves = []
    for path in audio_paths[i : i + CHUNK]:
        try:
            y, _ = librosa.load(path, sr=SR, mono=True)
            if len(y) < MAX_AUDIO:
                y = np.pad(y, (0, MAX_AUDIO - len(y)))
            else:
                y = y[:MAX_AUDIO]
        except Exception:
            y = np.zeros(MAX_AUDIO, dtype=np.float32)
            failed += 1
        batch_waves.append(y.astype(np.float32))

    inputs = processor(batch_waves, sampling_rate=SR,
                       return_tensors="pt", padding=True).input_values.to(device)
    with torch.no_grad():
        pooled = w2v(inputs).last_hidden_state.mean(dim=1)  # (B, 768)
    audio_feats.append(pooled.cpu().float())

audio_feats = torch.cat(audio_feats, dim=0)   # (N, 768)
torch.save(audio_feats, f"{CACHE_DIR}/audio_feats.pt")

size_mb = audio_feats.element_size() * audio_feats.nelement() / 1e6
print(f"Saved audio_feats : {audio_feats.shape}  ({size_mb:.1f} MB)")
print(f"Failed loads      : {failed}")

# DELETE wav2vec2 before loading RoBERTa
del w2v, processor, inputs, pooled, audio_feats
torch.cuda.empty_cache(); gc.collect()
print(f"GPU memory after freeing wav2vec2: "
      f"{torch.cuda.memory_allocated()/1e9:.2f} GB  ✓")


# ─────────────────────────────────────────────────────────────
# STEP 2 — RoBERTa: text → CLS token 768-d vector
#          Model is deleted immediately after extraction
# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 2/2 — RoBERTa text features")
print("="*55)

tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
roberta   = RobertaModel.from_pretrained("roberta-base").to(device)
roberta.eval()

print(f"GPU memory after loading RoBERTa: "
      f"{torch.cuda.memory_allocated()/1e9:.2f} GB")

text_feats = []

for i in tqdm(range(0, len(df), CHUNK), desc="RoBERTa batches"):
    batch = texts[i : i + CHUNK]
    enc   = tokenizer(batch, max_length=128, padding=True,
                      truncation=True, return_tensors="pt")
    enc   = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        cls = roberta(**enc).last_hidden_state[:, 0, :]   # (B, 768)
    text_feats.append(cls.cpu().float())

text_feats = torch.cat(text_feats, dim=0)   # (N, 768)
torch.save(text_feats, f"{CACHE_DIR}/text_feats.pt")

size_mb = text_feats.element_size() * text_feats.nelement() / 1e6
print(f"Saved text_feats  : {text_feats.shape}  ({size_mb:.1f} MB)")

del roberta, tokenizer, enc, cls, text_feats
torch.cuda.empty_cache(); gc.collect()
print(f"GPU memory after freeing RoBERTa: "
      f"{torch.cuda.memory_allocated()/1e9:.2f} GB  ✓")


# ─────────────────────────────────────────────────────────────
# STEP 3 — Save labels + reload everything as tensors for Cell 3
# ─────────────────────────────────────────────────────────────
labels = torch.tensor(raw_labels, dtype=torch.long)
torch.save(labels, f"{CACHE_DIR}/labels.pt")

# Reload into CPU RAM for Cell 3 (tiny — ~45 MB total)
audio_feats = torch.load(f"{CACHE_DIR}/audio_feats.pt")
text_feats  = torch.load(f"{CACHE_DIR}/text_feats.pt")
labels      = torch.load(f"{CACHE_DIR}/labels.pt")

print("\n── Final tensors loaded into RAM ──")
print(f"  audio_feats : {audio_feats.shape}  {audio_feats.dtype}")
print(f"  text_feats  : {text_feats.shape}  {text_feats.dtype}")
print(f"  labels      : {labels.shape}  {labels.dtype}")
print(f"  Stressed    : {(labels==1).sum().item()}")
print(f"  Not-stressed: {(labels==0).sum().item()}")
print(f"\nGPU memory now: {torch.cuda.memory_allocated()/1e9:.2f} GB")
print("Preprocessing complete ✓  (Cell 3 needs ~2-3 GB GPU)")


# ============================================================
# CELL 3 — STRESS DETECTION  (fast: all tensors on GPU)
# No DataLoader, no CPU↔GPU transfers per batch.
# Each epoch should take < 1 second on T4.
# ============================================================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_curve, auc, f1_score)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")

# ── Hyper-parameters ─────────────────────────────────────────
FEAT_DIM      = 768
FUSION_DIM    = 512
BATCH_SIZE    = 256
LR            = 3e-4
EPOCHS        = 80
VAL_SPLIT     = 0.15
PATIENCE      = 12
WARMUP_EPOCHS = 5


# ─────────────────────────────────────────────────────────────
# 1. Move ALL data to GPU once — zero per-batch transfer cost
# ─────────────────────────────────────────────────────────────
N_total = len(labels)
N_val   = int(N_total * VAL_SPLIT)
N_train = N_total - N_val

torch.manual_seed(42)
perm      = torch.randperm(N_total)
train_idx = perm[:N_train]
val_idx   = perm[N_train:]

af_gpu = audio_feats.to(device)    # (N, 768)
tf_gpu = text_feats.to(device)     # (N, 768)
lb_gpu = labels.float().to(device) # (N,)

af_train, af_val = af_gpu[train_idx], af_gpu[val_idx]
tf_train, tf_val = tf_gpu[train_idx], tf_gpu[val_idx]
lb_train, lb_val = lb_gpu[train_idx], lb_gpu[val_idx]

class_counts   = Counter(lb_train.long().cpu().tolist())
sample_weights = torch.tensor(
    [1.0 / class_counts[int(l)] for l in lb_train.cpu()], dtype=torch.float32
)

print(f"Train : {N_train}  |  Val : {N_val}")
print(f"Stressed: {class_counts[1]}  |  Not-stressed: {class_counts[0]}")
print(f"GPU mem after data upload: {torch.cuda.memory_allocated()/1e9:.2f} GB")


def get_batch(batch_size):
    """Balanced batch sampled entirely on GPU."""
    idx = torch.multinomial(sample_weights, batch_size, replacement=True)
    return af_train[idx], tf_train[idx], lb_train[idx]


# ─────────────────────────────────────────────────────────────
# 2. Model
# ─────────────────────────────────────────────────────────────
class StressClassifier(nn.Module):
    def __init__(self, feat_dim=FEAT_DIM, fusion_dim=FUSION_DIM):
        super().__init__()
        self.audio_enc = nn.Sequential(
            nn.Linear(feat_dim, fusion_dim), nn.LayerNorm(fusion_dim), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(fusion_dim, fusion_dim), nn.LayerNorm(fusion_dim), nn.GELU(),
        )
        self.text_enc = nn.Sequential(
            nn.Linear(feat_dim, fusion_dim), nn.LayerNorm(fusion_dim), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(fusion_dim, fusion_dim), nn.LayerNorm(fusion_dim), nn.GELU(),
        )
        self.audio_gate = nn.Sequential(nn.Linear(fusion_dim * 2, fusion_dim), nn.Sigmoid())
        self.text_gate  = nn.Sequential(nn.Linear(fusion_dim * 2, fusion_dim), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, audio, text):
        a    = self.audio_enc(audio)
        t    = self.text_enc(text)
        both = torch.cat([a, t], dim=-1)
        a    = a * self.audio_gate(both)
        t    = t * self.text_gate(both)
        return self.classifier(torch.cat([a, t], dim=-1)).squeeze(-1)


# ─────────────────────────────────────────────────────────────
# 3. Loss / optimiser / scheduler
# ─────────────────────────────────────────────────────────────
pos_weight = torch.tensor([class_counts[0] / class_counts[1]],
                            dtype=torch.float32).to(device)
criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

model     = StressClassifier().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)

def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS
    progress = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
    return 0.5 * (1.0 + np.cos(np.pi * progress))

scheduler       = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
steps_per_epoch = max(1, N_train // BATCH_SIZE)
n_params        = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Params: {n_params:,}  |  Steps/epoch: {steps_per_epoch}")


# ─────────────────────────────────────────────────────────────
# 4. Validate — entire val set in one forward pass (it's tiny)
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def validate():
    model.eval()
    out   = model(af_val, tf_val)
    loss  = criterion(out, lb_val).item()
    probs = out.sigmoid()
    preds = (probs > 0.5).float()

    tp = ((preds==1)&(lb_val==1)).sum().item()
    tn = ((preds==0)&(lb_val==0)).sum().item()
    fp = ((preds==1)&(lb_val==0)).sum().item()
    fn = ((preds==0)&(lb_val==1)).sum().item()

    acc    = (tp+tn)/(tp+tn+fp+fn)
    s_rec  = tp / max(1, tp+fn)
    ns_rec = tn / max(1, tn+fp)
    f1     = f1_score(lb_val.cpu().tolist(), preds.cpu().tolist(), average="macro")
    return loss, acc, f1, s_rec, ns_rec, probs.cpu().tolist(), preds.cpu().tolist(), lb_val.cpu().tolist()


# ─────────────────────────────────────────────────────────────
# 5. Overfit test
# ─────────────────────────────────────────────────────────────
print("\n── Overfit test (1 batch × 50 steps) ──")
_a, _t, _l = get_batch(128)
_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(50):
    model.train(); _opt.zero_grad()
    loss = F.binary_cross_entropy_with_logits(model(_a, _t), _l)
    loss.backward(); _opt.step()
    if (step + 1) % 10 == 0:
        acc = ((model(_a, _t).sigmoid() > 0.5).float() == _l).float().mean().item()
        print(f"  step {step+1:2d}  loss={loss.item():.4f}  acc={acc:.3f}")

model     = StressClassifier().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
print("Model re-initialised ✓\n")


# ─────────────────────────────────────────────────────────────
# 6. Training loop
# ─────────────────────────────────────────────────────────────
train_losses, val_losses = [], []
train_accs,   val_accs   = [], []
val_f1s                  = []
best_val_f1  = 0.0
no_improve   = 0
best_probs = best_preds = best_labels_saved = None

print(f"{'Ep':>3} | {'T-loss':>7} {'T-acc':>6} | "
      f"{'V-loss':>7} {'V-acc':>6} {'V-F1':>6} | "
      f"{'S-rec':>6} {'NS-rec':>6} | {'LR':>9} | Time")
print("─" * 85)

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    run_loss = correct = total = 0

    for _ in range(steps_per_epoch):
        a, t, lbl = get_batch(BATCH_SIZE)
        a   = a + torch.randn_like(a) * 0.015   # tiny noise augmentation
        t   = t + torch.randn_like(t) * 0.008

        optimizer.zero_grad()
        out  = model(a, t)
        loss = criterion(out, lbl)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        run_loss += loss.item()
        preds     = (out.sigmoid() > 0.5).float()
        correct  += (preds == lbl).sum().item()
        total    += lbl.size(0)

    t_loss = run_loss / steps_per_epoch
    t_acc  = correct / total
    v_loss, v_acc, v_f1, s_rec, ns_rec, vp, vpr, vl = validate()
    scheduler.step()

    train_losses.append(t_loss); val_losses.append(v_loss)
    train_accs.append(t_acc);    val_accs.append(v_acc)
    val_f1s.append(v_f1)

    cur_lr  = optimizer.param_groups[0]["lr"]
    elapsed = time.time() - t0
    marker  = " ◀" if v_f1 > best_val_f1 else ""

    print(f"{epoch:>3} | {t_loss:>7.4f} {t_acc:>6.3f} | "
          f"{v_loss:>7.4f} {v_acc:>6.3f} {v_f1:>6.3f} | "
          f"{s_rec:>6.3f} {ns_rec:>6.3f} | "
          f"{cur_lr:>9.2e} | {elapsed:.2f}s{marker}")

    if v_f1 > best_val_f1:
        best_val_f1 = v_f1
        no_improve  = 0
        torch.save(model.state_dict(), "best_stress_model.pt")
        best_probs, best_preds, best_labels_saved = vp, vpr, vl
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch}  (best F1: {best_val_f1:.4f})")
            break

print("─" * 85)
print(f"\n✓ Best validation F1 (macro): {best_val_f1:.4f}")


# ─────────────────────────────────────────────────────────────
# 7. Final report
# ─────────────────────────────────────────────────────────────
model.load_state_dict(torch.load("best_stress_model.pt", map_location=device))
print("\nClassification Report:")
print(classification_report(best_labels_saved, best_preds,
                             target_names=["not_stressed", "stressed"]))


# ─────────────────────────────────────────────────────────────
# 8. Plots
# ─────────────────────────────────────────────────────────────
epochs_ran = range(1, len(train_losses) + 1)
fig = plt.figure(figsize=(22, 5))
gs  = gridspec.GridSpec(1, 4, figure=fig)

ax1 = fig.add_subplot(gs[0])
ax1.plot(epochs_ran, train_losses, label="Train", color="#E07B54", lw=2)
ax1.plot(epochs_ran, val_losses,   label="Val",   color="#54A0E0", lw=2)
ax1.set_title("Loss", fontweight="bold"); ax1.set_xlabel("Epoch")
ax1.legend(); ax1.grid(alpha=0.3)

ax2 = fig.add_subplot(gs[1])
ax2.plot(epochs_ran, [a*100 for a in train_accs], label="Train Acc", color="#E07B54", lw=2)
ax2.plot(epochs_ran, [a*100 for a in val_accs],   label="Val Acc",   color="#54A0E0", lw=2)
ax2.plot(epochs_ran, [f*100 for f in val_f1s],    label="Val F1",    color="#50C878", lw=2, ls="--")
ax2.axhline(best_val_f1*100, ls=":", color="grey", lw=1,
            label=f"Best F1 {best_val_f1*100:.1f}%")
ax2.set_title("Accuracy & F1", fontweight="bold")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("%")
ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

ax3 = fig.add_subplot(gs[2])
cm  = confusion_matrix(best_labels_saved, best_preds, normalize="true")
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=["not_stressed","stressed"],
            yticklabels=["not_stressed","stressed"], ax=ax3)
ax3.set_title("Confusion Matrix\n(normalised)", fontweight="bold")
ax3.set_xlabel("Predicted"); ax3.set_ylabel("True")

ax4 = fig.add_subplot(gs[3])
fpr, tpr, _ = roc_curve(best_labels_saved, best_probs)
roc_auc     = auc(fpr, tpr)
ax4.plot(fpr, tpr, color="#E07B54", lw=2, label=f"AUC = {roc_auc:.3f}")
ax4.plot([0,1],[0,1], ls="--", color="grey", lw=1)
ax4.set_title("ROC Curve", fontweight="bold")
ax4.set_xlabel("False Positive Rate"); ax4.set_ylabel("True Positive Rate")
ax4.legend(); ax4.grid(alpha=0.3)

best_acc = max(val_accs)
plt.suptitle(
    f"Stress Detection  (wav2vec2 + RoBERTa → MLP)  —  "
    f"Acc: {best_acc*100:.1f}%  |  F1: {best_val_f1*100:.1f}%  |  AUC: {roc_auc:.3f}",
    fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("stress_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → stress_analysis.png")


# ============================================================
# CELL 1 — DATA LOADING
# Loads TWO datasets in parallel:
#
#  A) IEMOCAP  — speech audio + transcripts → stress labels
#               (same as before, kept identical)
#
#  B) WESAD    — HRV/physiological signals → stress labels
#     Each subject is a .pkl file with structure:
#       data['signal']['chest']['ECG']  (700 Hz) ← we derive HRV from this
#       data['signal']['wrist']['BVP']  ( 64 Hz) ← backup BVP for HRV
#       data['label']                            ← 1=baseline,2=stress,3=amusement
#
#     We use CHEST ECG (700 Hz) to extract R-peaks → RR intervals → HRV features
#     Labels: 2 → stressed=1,  1=baseline/3=amusement → not_stressed=0
# ============================================================

get_ipython().getoutput("pip install pandas librosa tqdm soundfile neurokit2 -q")

import os, pickle
import numpy as np
import pandas as pd
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────
# A) IEMOCAP
# ─────────────────────────────────────────────────────────────
IEMOCAP_STRESS_MAP = {
    'ang': 1, 'fru': 1, 'fea': 1, 'dis': 1,
    'neu': 0, 'hap': 0, 'exc': 0, 'sur': 0, 'sad': 0,
    'xxx': None
}
IEMOCAP_PATH = "/kaggle/input/datasets/dejolilandry/iemocapfullrelease/IEMOCAP_full_release"

iemocap_rows = []
for session in range(1, 6):
    emo_path   = os.path.join(IEMOCAP_PATH, f"Session{session}/dialog/EmoEvaluation")
    wav_path   = os.path.join(IEMOCAP_PATH, f"Session{session}/sentences/wav")
    trans_path = os.path.join(IEMOCAP_PATH, f"Session{session}/dialog/transcriptions")

    for file in os.listdir(emo_path):
        if not file.endswith(".txt"):
            continue
        with open(os.path.join(emo_path, file)) as f:
            lines = f.readlines()
        for line in lines:
            if not line.startswith("["):
                continue
            parts      = line.split("\t")
            utt_id     = parts[1]
            raw_emo    = parts[2].strip()
            stress_lbl = IEMOCAP_STRESS_MAP.get(raw_emo, None)
            if stress_lbl is None:
                continue
            wav_file = os.path.join(wav_path, utt_id.rsplit("_",1)[0], utt_id+".wav")
            if not os.path.exists(wav_file):
                continue
            transcript = ""
            trans_file = os.path.join(trans_path, file)
            if os.path.exists(trans_file):
                with open(trans_file) as tf:
                    for l in tf:
                        if utt_id in l:
                            transcript = l.split(":")[-1].strip()
                            break
            iemocap_rows.append({
                "audio_path": wav_file,
                "text":       transcript if transcript else "unknown",
                "stress":     stress_lbl,
                "orig_emotion": raw_emo
            })

iemocap_df = (pd.DataFrame(iemocap_rows)
                .dropna().drop_duplicates().reset_index(drop=True))

print(f"IEMOCAP — total: {len(iemocap_df)}  "
      f"stressed: {(iemocap_df.stress==1).sum()}  "
      f"not-stressed: {(iemocap_df.stress==0).sum()}")


# ─────────────────────────────────────────────────────────────
# B) WESAD
# ─────────────────────────────────────────────────────────────
# Dataset path on Kaggle — adjust to match your dataset slug
WESAD_PATH = "/kaggle/input/datasets/mohamedasem318/wesad-full-dataset/WESAD"

# Subject folders: S2, S3, S4, S5, S6, S7, S8, S9, S10, S11, S13, S14, S15, S16, S17
# (S1 and S12 are missing in the original release)
WESAD_SUBJECTS = [s for s in sorted(os.listdir(WESAD_PATH))
                  if s.startswith("S") and os.path.isdir(os.path.join(WESAD_PATH, s))]

ECG_FS   = 700    # Hz — chest ECG sampling rate
BVP_FS   = 64     # Hz — wrist BVP sampling rate
WIN_SEC  = 60     # seconds per analysis window
STEP_SEC = 30     # 50% overlap between windows

# WESAD labels: 1=baseline, 2=stress, 3=amusement, 0=transient
WESAD_STRESS_MAP = {2: 1, 1: 0, 3: 0}   # stress=1, baseline/amusement=0

wesad_rows = []

print(f"\nFound {len(WESAD_SUBJECTS)} WESAD subjects: {WESAD_SUBJECTS}")

for subj in tqdm(WESAD_SUBJECTS, desc="Loading WESAD subjects"):
    pkl_path = os.path.join(WESAD_PATH, subj, f"{subj}.pkl")
    if not os.path.exists(pkl_path):
        print(f"  WARN: {pkl_path} not found, skipping")
        continue

    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    # Raw signals
    ecg    = data["signal"]["chest"]["ECG"].flatten().astype(np.float32)   # (N,) 700Hz
    bvp    = data["signal"]["wrist"]["BVP"].flatten().astype(np.float32)   # (M,)  64Hz
    labels = data["label"].flatten().astype(np.int32)                      # (N,)  700Hz

    # Labels are at 700 Hz (same as ECG)
    win_samples  = WIN_SEC  * ECG_FS   # 42000 samples
    step_samples = STEP_SEC * ECG_FS   # 21000 samples

    n_windows = max(0, (len(ecg) - win_samples) // step_samples + 1)

    for w in range(n_windows):
        start = w * step_samples
        end   = start + win_samples

        ecg_win    = ecg[start:end]
        labels_win = labels[start:end]

        # Majority vote for label — skip if >20% transient (label=0)
        unique, counts = np.unique(labels_win, return_counts=True)
        label_counts   = dict(zip(unique, counts))
        transient_frac = label_counts.get(0, 0) / len(labels_win)
        if transient_frac > 0.20:
            continue

        # Dominant label (excluding 0)
        valid_counts = {k: v for k, v in label_counts.items()
                        if k in WESAD_STRESS_MAP}
        if not valid_counts:
            continue
        dominant_label = max(valid_counts, key=valid_counts.get)
        stress_lbl     = WESAD_STRESS_MAP[dominant_label]

        # Also store the wrist BVP window (resampled to match time)
        # BVP at 64Hz: scale start/end indices
        bvp_start = int(w * step_samples / ECG_FS * BVP_FS)
        bvp_end   = int(bvp_start + WIN_SEC * BVP_FS)
        if bvp_end > len(bvp):
            bvp_win = np.pad(bvp[bvp_start:], (0, bvp_end - len(bvp)))
        else:
            bvp_win = bvp[bvp_start:bvp_end]

        wesad_rows.append({
            "subject":    subj,
            "window_idx": w,
            "ecg":        ecg_win,    # raw ECG window (42000,) float32
            "bvp":        bvp_win,    # raw BVP window (3840,)  float32
            "stress":     stress_lbl,
            "orig_label": dominant_label
        })

wesad_df = pd.DataFrame(wesad_rows)
print(f"\nWESAD — total windows : {len(wesad_df)}")
print(f"  Stressed     (1)   : {(wesad_df.stress==1).sum()}")
print(f"  Not-stressed (0)   : {(wesad_df.stress==0).sum()}")
print(f"  Subjects           : {wesad_df.subject.nunique()}")
print(f"  Windows per subject:\n{wesad_df.groupby('subject').size().to_string()}")


# ============================================================
# CELL 2 — PREPROCESSING
#
# Stream A — IEMOCAP (speech + text):
#   wav2vec2-base  → mean-pool → 768-d audio feature
#   RoBERTa-base   → CLS token → 768-d text feature
#   (same as before, models deleted after use)
#
# Stream B — WESAD (HRV):
#   ECG 700Hz → NeuroKit2 R-peak detection → RR intervals
#   → 20 HRV features (time-domain + frequency-domain + nonlinear)
#   These are hand-crafted but clinically validated features —
#   no need for a pretrained model, so no memory pressure.
#
# All features saved to disk.  Cell 3 loads ~50MB total.
# ============================================================

get_ipython().getoutput("pip install transformers soundfile neurokit2 scipy -q")

import os, shutil, gc, time
import numpy as np
import pandas as pd
import torch
import librosa
import neurokit2 as nk
from scipy import signal as scipy_signal
from tqdm import tqdm
from transformers import (Wav2Vec2Model, Wav2Vec2Processor,
                          RobertaModel, RobertaTokenizer)

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SR        = 16000
MAX_AUDIO = 80000
CHUNK     = 128
CACHE_DIR = "feature_cache"
ECG_FS    = 700
HRV_FEATURES = [           # names for interpretability
    # Time-domain
    "mean_rr", "sdnn", "rmssd", "pnn50", "pnn20",
    "mean_hr", "std_hr", "min_hr", "max_hr",
    # Frequency-domain
    "lf_power", "hf_power", "lf_hf_ratio", "vlf_power", "total_power",
    # Nonlinear / Poincaré
    "sd1", "sd2", "sd1_sd2_ratio", "sample_entropy",
    # Morphological
    "cv_rr", "iqr_rr"
]
N_HRV = len(HRV_FEATURES)

if os.path.exists(CACHE_DIR):
    shutil.rmtree(CACHE_DIR)
os.makedirs(CACHE_DIR)

print(f"Device : {device}")


# ─────────────────────────────────────────────────────────────
# STEP 1 — IEMOCAP: wav2vec2 audio features
# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 1/4 — IEMOCAP wav2vec2 audio features")
print("="*55)

processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
w2v       = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device)
w2v.feature_extractor._freeze_parameters()
w2v.eval()
print(f"GPU: {torch.cuda.memory_allocated()/1e9:.2f} GB after loading wav2vec2")

audio_paths  = iemocap_df["audio_path"].tolist()
iemc_audio_f = []

for i in tqdm(range(0, len(iemocap_df), CHUNK), desc="wav2vec2"):
    batch_waves = []
    for path in audio_paths[i:i+CHUNK]:
        try:
            y, _ = librosa.load(path, sr=SR, mono=True)
            y    = y[:MAX_AUDIO] if len(y) >= MAX_AUDIO else np.pad(y, (0, MAX_AUDIO-len(y)))
        except Exception:
            y = np.zeros(MAX_AUDIO, dtype=np.float32)
        batch_waves.append(y.astype(np.float32))

    inp = processor(batch_waves, sampling_rate=SR,
                    return_tensors="pt", padding=True).input_values.to(device)
    with torch.no_grad():
        pooled = w2v(inp).last_hidden_state.mean(dim=1)
    iemc_audio_f.append(pooled.cpu().float())

iemc_audio_feats = torch.cat(iemc_audio_f)
torch.save(iemc_audio_feats, f"{CACHE_DIR}/iemc_audio.pt")
print(f"Saved iemc_audio : {iemc_audio_feats.shape}")

del w2v, processor, inp, pooled, iemc_audio_f, iemc_audio_feats
torch.cuda.empty_cache(); gc.collect()
print(f"GPU after freeing wav2vec2: {torch.cuda.memory_allocated()/1e9:.2f} GB ✓")


# ─────────────────────────────────────────────────────────────
# STEP 2 — IEMOCAP: RoBERTa text features
# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 2/4 — IEMOCAP RoBERTa text features")
print("="*55)

tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
roberta   = RobertaModel.from_pretrained("roberta-base").to(device)
roberta.eval()

texts      = iemocap_df["text"].tolist()
iemc_txt_f = []

for i in tqdm(range(0, len(iemocap_df), CHUNK), desc="RoBERTa"):
    enc = tokenizer(texts[i:i+CHUNK], max_length=128, padding=True,
                    truncation=True, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        cls = roberta(**enc).last_hidden_state[:, 0, :]
    iemc_txt_f.append(cls.cpu().float())

iemc_text_feats = torch.cat(iemc_txt_f)
torch.save(iemc_text_feats, f"{CACHE_DIR}/iemc_text.pt")
print(f"Saved iemc_text  : {iemc_text_feats.shape}")

del roberta, tokenizer, enc, cls, iemc_txt_f, iemc_text_feats
torch.cuda.empty_cache(); gc.collect()
print(f"GPU after freeing RoBERTa: {torch.cuda.memory_allocated()/1e9:.2f} GB ✓")


# ─────────────────────────────────────────────────────────────
# STEP 3 — IEMOCAP labels
# ─────────────────────────────────────────────────────────────
iemc_labels = torch.tensor(iemocap_df["stress"].values, dtype=torch.long)
torch.save(iemc_labels, f"{CACHE_DIR}/iemc_labels.pt")
print(f"\nSaved iemc_labels: {iemc_labels.shape}  "
      f"stressed={( iemc_labels==1).sum().item()}  "
      f"not-stressed={(iemc_labels==0).sum().item()}")


# ─────────────────────────────────────────────────────────────
# STEP 4 — WESAD: HRV feature extraction from ECG
# ─────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 3/4 — WESAD HRV feature extraction")
print("="*55)

def extract_hrv_features(ecg_window, fs=ECG_FS):
    """
    Extract 20 clinically validated HRV features from a raw ECG window.
    Returns a (20,) float32 array.  Returns zeros on failure.
    """
    try:
        # R-peak detection via NeuroKit2 (Pan-Tompkins algorithm)
        _, info = nk.ecg_peaks(ecg_window, sampling_rate=fs, method="pantompkins1985")
        r_peaks = info["ECG_R_Peaks"]

        if len(r_peaks) < 4:   # need at least 4 peaks for HRV
            return np.zeros(N_HRV, dtype=np.float32)

        # RR intervals in milliseconds
        rr_ms = np.diff(r_peaks) / fs * 1000.0

        # ── Time-domain ──────────────────────────────────────
        mean_rr = np.mean(rr_ms)
        sdnn    = np.std(rr_ms, ddof=1)
        rmssd   = np.sqrt(np.mean(np.diff(rr_ms)**2))
        pnn50   = np.sum(np.abs(np.diff(rr_ms)) > 50) / len(rr_ms) * 100
        pnn20   = np.sum(np.abs(np.diff(rr_ms)) > 20) / len(rr_ms) * 100
        hr      = 60000.0 / rr_ms   # instantaneous HR in bpm
        mean_hr = np.mean(hr)
        std_hr  = np.std(hr, ddof=1)
        min_hr  = np.min(hr)
        max_hr  = np.max(hr)

        # ── Frequency-domain (Welch PSD on RR series) ────────
        # Interpolate RR to uniform 4Hz grid for spectral analysis
        t_rr      = np.cumsum(rr_ms) / 1000.0   # seconds
        t_uniform = np.arange(t_rr[0], t_rr[-1], 0.25)
        rr_interp = np.interp(t_uniform, t_rr, rr_ms)

        f, psd = scipy_signal.welch(rr_interp, fs=4.0, nperseg=min(256, len(rr_interp)))
        vlf_mask = (f >= 0.003) & (f < 0.04)
        lf_mask  = (f >= 0.04)  & (f < 0.15)
        hf_mask  = (f >= 0.15)  & (f < 0.40)

        vlf_power   = np.trapz(psd[vlf_mask], f[vlf_mask]) if vlf_mask.any() else 0.0
        lf_power    = np.trapz(psd[lf_mask],  f[lf_mask])  if lf_mask.any()  else 0.0
        hf_power    = np.trapz(psd[hf_mask],  f[hf_mask])  if hf_mask.any()  else 0.0
        total_power = lf_power + hf_power + vlf_power + 1e-10
        lf_hf_ratio = lf_power / (hf_power + 1e-10)

        # ── Nonlinear / Poincaré ──────────────────────────────
        sd1 = np.std(np.diff(rr_ms) / np.sqrt(2), ddof=1)
        sd2 = np.sqrt(2 * sdnn**2 - 0.5 * np.std(np.diff(rr_ms), ddof=1)**2 + 1e-10)
        sd1_sd2_ratio = sd1 / (sd2 + 1e-10)

        # Sample entropy (simplified — use pyhrv or manual impl)
        def _sampen(rr, m=2, r_tol=0.2):
            r = r_tol * np.std(rr, ddof=1)
            N = len(rr)
            def _phi(m_):
                count = 0
                for i in range(N - m_):
                    template = rr[i:i+m_]
                    for j in range(i+1, N - m_):
                        if np.max(np.abs(rr[j:j+m_] - template)) < r:
                            count += 1
                return count
            B = _phi(m);  A = _phi(m+1)
            return -np.log((A+1e-10)/(B+1e-10))

        # Use short subsample for speed (sample entropy is O(N²))
        rr_sub       = rr_ms[:min(50, len(rr_ms))]
        sample_entr  = _sampen(rr_sub)

        # ── Morphological ─────────────────────────────────────
        cv_rr  = sdnn / (mean_rr + 1e-10) * 100
        iqr_rr = np.percentile(rr_ms, 75) - np.percentile(rr_ms, 25)

        feats = np.array([
            mean_rr, sdnn, rmssd, pnn50, pnn20,
            mean_hr, std_hr, min_hr, max_hr,
            lf_power, hf_power, lf_hf_ratio, vlf_power, total_power,
            sd1, sd2, sd1_sd2_ratio, sample_entr,
            cv_rr, iqr_rr
        ], dtype=np.float32)

        # Clip extreme values (artefacts)
        feats = np.clip(feats, -1e6, 1e6)
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        return feats

    except Exception:
        return np.zeros(N_HRV, dtype=np.float32)


hrv_features = []
hrv_labels   = []
failed_hrv   = 0

for _, row in tqdm(wesad_df.iterrows(), total=len(wesad_df), desc="HRV extraction"):
    feats = extract_hrv_features(row["ecg"], fs=ECG_FS)
    if feats.sum() == 0:
        failed_hrv += 1
    hrv_features.append(feats)
    hrv_labels.append(row["stress"])

hrv_feats  = torch.tensor(np.stack(hrv_features), dtype=torch.float32)
hrv_labels = torch.tensor(hrv_labels, dtype=torch.long)

# Z-score normalise HRV features (important — LF power is in different units to pNN50)
hrv_mean = hrv_feats.mean(dim=0, keepdim=True)
hrv_std  = hrv_feats.std(dim=0, keepdim=True) + 1e-6
hrv_feats_norm = (hrv_feats - hrv_mean) / hrv_std

torch.save(hrv_feats_norm, f"{CACHE_DIR}/wesad_hrv.pt")
torch.save(hrv_labels,     f"{CACHE_DIR}/wesad_labels.pt")
torch.save(hrv_mean,       f"{CACHE_DIR}/hrv_mean.pt")   # save for inference
torch.save(hrv_std,        f"{CACHE_DIR}/hrv_std.pt")

print(f"\nSaved wesad_hrv    : {hrv_feats_norm.shape}")
print(f"Saved wesad_labels : {hrv_labels.shape}  "
      f"stressed={(hrv_labels==1).sum().item()}  "
      f"not-stressed={(hrv_labels==0).sum().item()}")
print(f"Failed HRV windows : {failed_hrv}/{len(wesad_df)}")
print(f"\nHRV feature stats:")
for i, name in enumerate(HRV_FEATURES):
    print(f"  {name:<20} mean={hrv_feats[:,i].mean():.2f}  std={hrv_feats[:,i].std():.2f}")


# ─────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────
print("\n── Cache summary ──")
total_mb = 0
for f in sorted(os.listdir(CACHE_DIR)):
    mb = os.path.getsize(os.path.join(CACHE_DIR, f)) / 1e6
    total_mb += mb
    print(f"  {f:<30} {mb:.1f} MB")
print(f"  {'TOTAL':<30} {total_mb:.1f} MB")
print("\nPreprocessing complete ✓")


# ============================================================
# CELL 3 — DEEP FUSION STRESS DETECTION
#
# Architecture — three encoder streams fused with attention:
#
#  Stream 1: IEMOCAP Audio   (768-d wav2vec2) ──┐
#  Stream 2: IEMOCAP Text    (768-d RoBERTa)  ──┼─► Modality-Aware
#  Stream 3: WESAD HRV       ( 20-d features) ──┘    Fusion → output
#
# Fusion strategy: "Deep Tensor Fusion" inspired by
#   Zadeh et al. (2017) Tensor Fusion Network for Multimodal Sentiment Analysis
#   — each pair of streams is cross-attended, then all streams
#     are concatenated and passed through a gated highway MLP.
#
# Since IEMOCAP (speech utterances) and WESAD (continuous 60s windows)
# don't have paired samples, we train TWO separate branches:
#
#   Branch A: Audio + Text  (IEMOCAP data only)
#   Branch B: HRV           (WESAD data only)
#
# Both branches share a common classifier head via a
# LEARNED MODALITY DROPOUT technique — during training, each
# branch is randomly dropped 30% of the time so the classifier
# learns to work with any subset of available modalities.
# At inference you can use either or both branches.
#
# This is the standard approach when datasets don't have
# exact sample-level alignment across modalities.
# ============================================================

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_curve, auc, f1_score)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")

# ── Hyper-parameters ─────────────────────────────────────────
AUDIO_DIM      = 768
TEXT_DIM       = 768
HRV_DIM        = 20
PROJ_DIM       = 256   # each stream projects to this size
FUSION_DIM     = 512   # after concatenation of projected streams
BATCH_SIZE     = 256
LR             = 3e-4
EPOCHS         = 80
VAL_SPLIT      = 0.15
PATIENCE       = 12
WARMUP_EPOCHS  = 5
MODAL_DROP_P   = 0.3   # probability of dropping each modality during training


# ─────────────────────────────────────────────────────────────
# 1. Load cached features
# ─────────────────────────────────────────────────────────────
CACHE_DIR = "feature_cache"

iemc_audio  = torch.load(f"{CACHE_DIR}/iemc_audio.pt")    # (N_i, 768)
iemc_text   = torch.load(f"{CACHE_DIR}/iemc_text.pt")     # (N_i, 768)
iemc_labels = torch.load(f"{CACHE_DIR}/iemc_labels.pt")   # (N_i,)
wesad_hrv   = torch.load(f"{CACHE_DIR}/wesad_hrv.pt")     # (N_w, 20)
wesad_labels= torch.load(f"{CACHE_DIR}/wesad_labels.pt")  # (N_w,)

N_iemc  = len(iemc_labels)
N_wesad = len(wesad_labels)
print(f"IEMOCAP samples : {N_iemc}   "
      f"stressed={(iemc_labels==1).sum().item()}  "
      f"not-stressed={(iemc_labels==0).sum().item()}")
print(f"WESAD samples   : {N_wesad}  "
      f"stressed={(wesad_labels==1).sum().item()}  "
      f"not-stressed={(wesad_labels==0).sum().item()}")


# ─────────────────────────────────────────────────────────────
# 2. Build train/val splits for EACH dataset separately
# ─────────────────────────────────────────────────────────────
def split_dataset(n, val_split=VAL_SPLIT, seed=42):
    torch.manual_seed(seed)
    perm    = torch.randperm(n)
    n_val   = int(n * val_split)
    return perm[n_val:], perm[:n_val]   # train, val

iemc_train_idx, iemc_val_idx   = split_dataset(N_iemc)
wesad_train_idx, wesad_val_idx = split_dataset(N_wesad)

# Push everything to GPU (tiny)
def to_gpu(t): return t.to(device)

ia_tr = to_gpu(iemc_audio[iemc_train_idx]);   ia_val = to_gpu(iemc_audio[iemc_val_idx])
it_tr = to_gpu(iemc_text[iemc_train_idx]);    it_val = to_gpu(iemc_text[iemc_val_idx])
il_tr = to_gpu(iemc_labels[iemc_train_idx].float()); il_val = to_gpu(iemc_labels[iemc_val_idx].float())

wh_tr = to_gpu(wesad_hrv[wesad_train_idx]);   wh_val = to_gpu(wesad_hrv[wesad_val_idx])
wl_tr = to_gpu(wesad_labels[wesad_train_idx].float()); wl_val = to_gpu(wesad_labels[wesad_val_idx].float())

# Balanced sampler weights for each dataset
def make_weights(labels_tensor):
    counts = Counter(labels_tensor.long().cpu().tolist())
    return torch.tensor([1.0/counts[int(l)] for l in labels_tensor.cpu()], dtype=torch.float32)

iemc_w  = make_weights(il_tr)
wesad_w = make_weights(wl_tr)

print(f"\nTrain — IEMOCAP: {len(il_tr)}  WESAD: {len(wl_tr)}")
print(f"Val   — IEMOCAP: {len(il_val)}  WESAD: {len(wl_val)}")
print(f"GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB")


# ─────────────────────────────────────────────────────────────
# 3. Model — Deep Fusion with Modality-Aware Attention
# ─────────────────────────────────────────────────────────────
class ModalityEncoder(nn.Module):
    """Project one modality to PROJ_DIM with residual + LayerNorm."""
    def __init__(self, in_dim, proj_dim=PROJ_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, proj_dim*2), nn.LayerNorm(proj_dim*2), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(proj_dim*2, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(),
        )
        # Residual projection if dims differ
        self.residual = nn.Linear(in_dim, proj_dim) if in_dim != proj_dim else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.residual(x)


class CrossModalGate(nn.Module):
    """
    Lightweight cross-modal gating:
    given two feature vectors A and B, returns gated_A and gated_B
    where each is conditioned on the other.
    """
    def __init__(self, dim=PROJ_DIM):
        super().__init__()
        self.gate_a = nn.Sequential(nn.Linear(dim*2, dim), nn.Sigmoid())
        self.gate_b = nn.Sequential(nn.Linear(dim*2, dim), nn.Sigmoid())

    def forward(self, a, b):
        both = torch.cat([a, b], dim=-1)
        return a * self.gate_a(both), b * self.gate_b(both)


class DeepFusionClassifier(nn.Module):
    """
    Three-stream deep fusion classifier.

    Modes (controlled by which inputs are not None):
      'speech' : audio + text   (IEMOCAP)
      'hrv'    : hrv only       (WESAD)
      'full'   : audio + text + hrv  (both datasets, inference-time fusion)
    """
    def __init__(self):
        super().__init__()
        # Per-modality encoders
        self.audio_enc = ModalityEncoder(AUDIO_DIM, PROJ_DIM)
        self.text_enc  = ModalityEncoder(TEXT_DIM,  PROJ_DIM)
        self.hrv_enc   = ModalityEncoder(HRV_DIM,   PROJ_DIM)

        # Cross-modal gates between each pair
        self.audio_text_gate = CrossModalGate(PROJ_DIM)
        self.audio_hrv_gate  = CrossModalGate(PROJ_DIM)
        self.text_hrv_gate   = CrossModalGate(PROJ_DIM)

        # Modality-presence embedding
        # Learned 32-d embedding per presence pattern: (has_audio, has_text, has_hrv)
        # 8 possible combinations → embedding table of size 8
        self.presence_emb = nn.Embedding(8, 32)

        # Final classifier: concatenate all 3 projected streams + presence emb
        # 3 × PROJ_DIM + 32 → FUSION_DIM → 1
        self.classifier = nn.Sequential(
            nn.Linear(PROJ_DIM*3 + 32, FUSION_DIM),
            nn.LayerNorm(FUSION_DIM), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(FUSION_DIM, 128),
            nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, audio=None, text=None, hrv=None, training_drop=False):
        B = (audio if audio is not None else
             text  if text  is not None else hrv).shape[0]

        # Modality dropout during training (forces robustness)
        if training_drop:
            if audio is not None and torch.rand(1).item() < MODAL_DROP_P:
                audio = None
            if text  is not None and torch.rand(1).item() < MODAL_DROP_P:
                text  = None
            if hrv   is not None and torch.rand(1).item() < MODAL_DROP_P:
                hrv   = None
            # Never drop ALL modalities
            if audio is None and text is None and hrv is None:
                audio = torch.zeros(B, AUDIO_DIM, device=device)

        # Encode each available modality; use zeros for missing
        zeros = torch.zeros(B, PROJ_DIM, device=device)
        a = self.audio_enc(audio) if audio is not None else zeros.clone()
        t = self.text_enc(text)   if text  is not None else zeros.clone()
        h = self.hrv_enc(hrv)     if hrv   is not None else zeros.clone()

        # Cross-modal gating (only between present modalities)
        has_a = audio is not None
        has_t = text  is not None
        has_h = hrv   is not None

        if has_a and has_t:
            a, t = self.audio_text_gate(a, t)
        if has_a and has_h:
            a, h = self.audio_hrv_gate(a, h)
        if has_t and has_h:
            t, h = self.text_hrv_gate(t, h)

        # Presence pattern → index 0-7
        presence_idx = torch.tensor(
            [int(has_a)*4 + int(has_t)*2 + int(has_h)*1],
            device=device
        ).expand(B)
        pres_emb = self.presence_emb(presence_idx)   # (B, 32)

        fused = torch.cat([a, t, h, pres_emb], dim=-1)  # (B, 3*256+32)
        return self.classifier(fused).squeeze(-1)        # (B,)


# ─────────────────────────────────────────────────────────────
# 4. Loss / optimiser / LR schedule
# ─────────────────────────────────────────────────────────────
# Separate pos_weights for each dataset
iemc_counts  = Counter(il_tr.long().cpu().tolist())
wesad_counts = Counter(wl_tr.long().cpu().tolist())
iemc_pw  = torch.tensor([iemc_counts[0]/iemc_counts[1]],  dtype=torch.float32).to(device)
wesad_pw = torch.tensor([wesad_counts[0]/wesad_counts[1]], dtype=torch.float32).to(device)

iemc_criterion  = nn.BCEWithLogitsLoss(pos_weight=iemc_pw)
wesad_criterion = nn.BCEWithLogitsLoss(pos_weight=wesad_pw)

model     = DeepFusionClassifier().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)

def lr_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS
    prog = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
    return 0.5 * (1.0 + np.cos(np.pi * prog))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nModel params: {n_params:,}")


# ─────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────
def get_iemc_batch(bs):
    idx = torch.multinomial(iemc_w, bs, replacement=True)
    return ia_tr[idx], it_tr[idx], il_tr[idx]

def get_wesad_batch(bs):
    idx = torch.multinomial(wesad_w, bs, replacement=True)
    return wh_tr[idx], wl_tr[idx]

@torch.no_grad()
def validate():
    model.eval()
    results = {}

    # IEMOCAP val — speech mode
    out_i  = model(audio=ia_val, text=it_val, hrv=None)
    loss_i = iemc_criterion(out_i, il_val).item()
    pred_i = (out_i.sigmoid() > 0.5).float()
    f1_i   = f1_score(il_val.cpu().tolist(), pred_i.cpu().tolist(), average="macro")
    acc_i  = (pred_i == il_val).float().mean().item()
    results["iemc"] = dict(loss=loss_i, acc=acc_i, f1=f1_i,
                           probs=out_i.sigmoid().cpu().tolist(),
                           preds=pred_i.cpu().tolist(),
                           labels=il_val.cpu().tolist())

    # WESAD val — HRV mode
    out_w  = model(audio=None, text=None, hrv=wh_val)
    loss_w = wesad_criterion(out_w, wl_val).item()
    pred_w = (out_w.sigmoid() > 0.5).float()
    f1_w   = f1_score(wl_val.cpu().tolist(), pred_w.cpu().tolist(), average="macro")
    acc_w  = (pred_w == wl_val).float().mean().item()
    results["wesad"] = dict(loss=loss_w, acc=acc_w, f1=f1_w,
                            probs=out_w.sigmoid().cpu().tolist(),
                            preds=pred_w.cpu().tolist(),
                            labels=wl_val.cpu().tolist())

    # Combined F1 (average of both)
    results["combined_f1"] = (f1_i + f1_w) / 2.0
    return results


# ─────────────────────────────────────────────────────────────
# 5. Overfit test
# ─────────────────────────────────────────────────────────────
print("\n── Overfit test ──")
_a, _t, _il = get_iemc_batch(64)
_h, _wl     = get_wesad_batch(64)
_opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for step in range(60):
    model.train(); _opt.zero_grad()
    loss  = iemc_criterion(model(audio=_a, text=_t), _il)
    loss += wesad_criterion(model(hrv=_h), _wl)
    loss.backward(); _opt.step()
    if (step+1) % 20 == 0:
        acc_i = ((model(audio=_a,text=_t).sigmoid()>0.5).float()==_il).float().mean().item()
        acc_w = ((model(hrv=_h).sigmoid()>0.5).float()==_wl).float().mean().item()
        print(f"  step {step+1}  loss={loss.item():.4f}  "
              f"iemc-acc={acc_i:.3f}  wesad-acc={acc_w:.3f}")

model     = DeepFusionClassifier().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
print("Model re-initialised ✓\n")


# ─────────────────────────────────────────────────────────────
# 6. Training loop
# Alternates batches: one IEMOCAP step → one WESAD step per iteration
# ─────────────────────────────────────────────────────────────
steps_per_epoch = max(len(il_tr), len(wl_tr)) // BATCH_SIZE

iemc_losses,  wesad_losses  = [], []
iemc_f1s,     wesad_f1s     = [], []
iemc_accs,    wesad_accs    = [], []
best_combined_f1 = 0.0
no_improve       = 0
best_results     = None

print(f"{'Ep':>3} | {'iLoss':>7} {'iAcc':>6} {'iF1':>6} | "
      f"{'wLoss':>7} {'wAcc':>6} {'wF1':>6} | {'Comb':>6} | {'LR':>9} | Time")
print("─" * 90)

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    run_il = run_wl = ci = cw = ti = tw = 0

    for _ in range(steps_per_epoch):
        optimizer.zero_grad()

        # ── IEMOCAP step (audio + text) ──
        a, t, il = get_iemc_batch(BATCH_SIZE)
        a = a + torch.randn_like(a) * 0.015
        t = t + torch.randn_like(t) * 0.010
        out_i   = model(audio=a, text=t, training_drop=True)
        loss_i  = iemc_criterion(out_i, il)

        # ── WESAD step (HRV) ──
        h, wl   = get_wesad_batch(BATCH_SIZE)
        h       = h + torch.randn_like(h) * 0.010
        out_w   = model(hrv=h, training_drop=True)
        loss_w  = wesad_criterion(out_w, wl)

        # Combined loss — equal weighting
        loss = loss_i + loss_w
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        run_il += loss_i.item(); run_wl += loss_w.item()
        ci += ((out_i.sigmoid()>0.5).float()==il).sum().item(); ti += il.size(0)
        cw += ((out_w.sigmoid()>0.5).float()==wl).sum().item(); tw += wl.size(0)

    v = validate()
    scheduler.step()

    iemc_losses.append(run_il/steps_per_epoch)
    wesad_losses.append(run_wl/steps_per_epoch)
    iemc_f1s.append(v["iemc"]["f1"])
    wesad_f1s.append(v["wesad"]["f1"])
    iemc_accs.append(v["iemc"]["acc"])
    wesad_accs.append(v["wesad"]["acc"])

    comb = v["combined_f1"]
    cur_lr  = optimizer.param_groups[0]["lr"]
    elapsed = time.time() - t0
    marker  = " ◀" if comb > best_combined_f1 else ""

    print(f"{epoch:>3} | "
          f"{run_il/steps_per_epoch:>7.4f} {v['iemc']['acc']:>6.3f} {v['iemc']['f1']:>6.3f} | "
          f"{run_wl/steps_per_epoch:>7.4f} {v['wesad']['acc']:>6.3f} {v['wesad']['f1']:>6.3f} | "
          f"{comb:>6.3f} | {cur_lr:>9.2e} | {elapsed:.1f}s{marker}")

    if comb > best_combined_f1:
        best_combined_f1 = comb
        no_improve       = 0
        torch.save(model.state_dict(), "best_fusion_model.pt")
        best_results = v
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print(f"\n  Early stopping at epoch {epoch}")
            break

print("─" * 90)
print(f"\n✓ Best combined F1: {best_combined_f1:.4f}  "
      f"(IEMOCAP F1: {best_results['iemc']['f1']:.4f}  "
      f"WESAD F1: {best_results['wesad']['f1']:.4f})")


# ─────────────────────────────────────────────────────────────
# 7. Classification reports
# ─────────────────────────────────────────────────────────────
model.load_state_dict(torch.load("best_fusion_model.pt", map_location=device))

print("\n── IEMOCAP (Speech + Text) ──")
print(classification_report(best_results["iemc"]["labels"],
                             best_results["iemc"]["preds"],
                             target_names=["not_stressed","stressed"]))

print("── WESAD (HRV) ──")
print(classification_report(best_results["wesad"]["labels"],
                             best_results["wesad"]["preds"],
                             target_names=["not_stressed","stressed"]))


# ─────────────────────────────────────────────────────────────
# 8. Plots — 2 rows × 4 cols
# ─────────────────────────────────────────────────────────────
epochs_ran = range(1, len(iemc_losses)+1)
fig, axes  = plt.subplots(2, 4, figsize=(24, 9))

# Row 0 — IEMOCAP
ax = axes[0,0]
ax.plot(epochs_ran, iemc_losses, color="#E07B54", lw=2)
ax.set_title("IEMOCAP Loss", fontweight="bold"); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)

ax = axes[0,1]
ax.plot(epochs_ran, [a*100 for a in iemc_accs], label="Acc", color="#54A0E0", lw=2)
ax.plot(epochs_ran, [f*100 for f in iemc_f1s],  label="F1",  color="#50C878", lw=2, ls="--")
ax.axhline(best_results["iemc"]["f1"]*100, ls=":", color="grey", lw=1)
ax.set_title("IEMOCAP Acc & F1", fontweight="bold"); ax.set_xlabel("Epoch"); ax.set_ylabel("%")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[0,2]
cm = confusion_matrix(best_results["iemc"]["labels"], best_results["iemc"]["preds"], normalize="true")
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=["not_s","stressed"], yticklabels=["not_s","stressed"], ax=ax)
ax.set_title("IEMOCAP Confusion\n(normalised)", fontweight="bold")

ax = axes[0,3]
fpr,tpr,_ = roc_curve(best_results["iemc"]["labels"], best_results["iemc"]["probs"])
ax.plot(fpr,tpr, color="#E07B54", lw=2, label=f"AUC={auc(fpr,tpr):.3f}")
ax.plot([0,1],[0,1], ls="--", color="grey", lw=1)
ax.set_title("IEMOCAP ROC", fontweight="bold"); ax.legend(); ax.grid(alpha=0.3)

# Row 1 — WESAD
ax = axes[1,0]
ax.plot(epochs_ran, wesad_losses, color="#9B59B6", lw=2)
ax.set_title("WESAD Loss", fontweight="bold"); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)

ax = axes[1,1]
ax.plot(epochs_ran, [a*100 for a in wesad_accs], label="Acc", color="#54A0E0", lw=2)
ax.plot(epochs_ran, [f*100 for f in wesad_f1s],  label="F1",  color="#50C878", lw=2, ls="--")
ax.axhline(best_results["wesad"]["f1"]*100, ls=":", color="grey", lw=1)
ax.set_title("WESAD Acc & F1", fontweight="bold"); ax.set_xlabel("Epoch"); ax.set_ylabel("%")
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1,2]
cm = confusion_matrix(best_results["wesad"]["labels"], best_results["wesad"]["preds"], normalize="true")
sns.heatmap(cm, annot=True, fmt=".2f", cmap="Purples",
            xticklabels=["not_s","stressed"], yticklabels=["not_s","stressed"], ax=ax)
ax.set_title("WESAD Confusion\n(normalised)", fontweight="bold")

ax = axes[1,3]
fpr,tpr,_ = roc_curve(best_results["wesad"]["labels"], best_results["wesad"]["probs"])
ax.plot(fpr,tpr, color="#9B59B6", lw=2, label=f"AUC={auc(fpr,tpr):.3f}")
ax.plot([0,1],[0,1], ls="--", color="grey", lw=1)
ax.set_title("WESAD ROC", fontweight="bold"); ax.legend(); ax.grid(alpha=0.3)

plt.suptitle(
    f"Deep Fusion Stress Detection  (Speech+Text  ⊕  HRV)\n"
    f"Best Combined F1: {best_combined_f1:.3f}  |  "
    f"IEMOCAP F1: {best_results['iemc']['f1']:.3f}  |  "
    f"WESAD F1: {best_results['wesad']['f1']:.3f}",
    fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("fusion_stress_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("Plot saved → fusion_stress_analysis.png")


# ============================================================
# CELL 4 — SAVE MODEL FOR INFERENCE
# Saves everything needed to run the model on new data:
#   1. Model weights
#   2. Model architecture (full state for rebuild)
#   3. HRV normalisation stats (mean/std from training)
#   4. A self-contained inference function you can import anywhere
# ============================================================

import torch
import json
import os
import numpy as np

SAVE_DIR = "saved_model"
os.makedirs(SAVE_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 1. Load best weights and save with full config
# ─────────────────────────────────────────────────────────────
model.load_state_dict(torch.load("best_fusion_model.pt", map_location=device))
model.eval()

# Save weights
torch.save(model.state_dict(), f"{SAVE_DIR}/model_weights.pt")

# Save full model (weights + architecture) — easier to load later
torch.save(model, f"{SAVE_DIR}/model_full.pt")

print("✓ Weights saved  →", f"{SAVE_DIR}/model_weights.pt")
print("✓ Full model saved →", f"{SAVE_DIR}/model_full.pt")


# ─────────────────────────────────────────────────────────────
# 2. Save HRV normalisation stats
# ─────────────────────────────────────────────────────────────
hrv_mean = torch.load(f"{CACHE_DIR}/hrv_mean.pt")
hrv_std  = torch.load(f"{CACHE_DIR}/hrv_std.pt")

torch.save(hrv_mean, f"{SAVE_DIR}/hrv_mean.pt")
torch.save(hrv_std,  f"{SAVE_DIR}/hrv_std.pt")

print("✓ HRV stats saved  →", f"{SAVE_DIR}/hrv_mean.pt / hrv_std.pt")


# ─────────────────────────────────────────────────────────────
# 3. Save config as JSON (hyperparameters + feature names)
# ─────────────────────────────────────────────────────────────
config = {
    "model_name":    "DeepFusionStressClassifier",
    "audio_dim":     AUDIO_DIM,
    "text_dim":      TEXT_DIM,
    "hrv_dim":       HRV_DIM,
    "proj_dim":      PROJ_DIM,
    "fusion_dim":    FUSION_DIM,
    "hrv_features":  HRV_FEATURES,          # list of 20 feature names in order
    "wav2vec2_model": "facebook/wav2vec2-base",
    "roberta_model":  "roberta-base",
    "sample_rate":    16000,
    "max_audio_len":  80000,
    "ecg_fs":         700,
    "hrv_window_sec": 60,
    "hrv_step_sec":   30,
    "labels":        {0: "not_stressed", 1: "stressed"},
    "best_val_metrics": {
        "combined_f1": round(best_combined_f1, 4),
        "iemocap_f1":  round(best_results["iemc"]["f1"],  4),
        "wesad_f1":    round(best_results["wesad"]["f1"], 4),
        "iemocap_acc": round(best_results["iemc"]["acc"], 4),
        "wesad_acc":   round(best_results["wesad"]["acc"],4),
    }
}

with open(f"{SAVE_DIR}/config.json", "w") as f:
    json.dump(config, f, indent=2)

print("✓ Config saved     →", f"{SAVE_DIR}/config.json")


# ─────────────────────────────────────────────────────────────
# 4. Save self-contained inference script
# ─────────────────────────────────────────────────────────────
inference_code = '''"""
stress_inference.py — Self-contained inference for DeepFusionStressClassifier

Usage examples:
    # Speech only (audio file + transcript)
    result = predict_speech("path/to/audio.wav", "I feel terrible today")

    # HRV only (raw ECG numpy array at 700 Hz)
    result = predict_hrv(ecg_array)

    # Both modalities fused
    result = predict_fusion("path/to/audio.wav", "transcript text", ecg_array)

Each function returns:
    {
        "label":       "stressed" or "not_stressed",
        "probability": float (0-1, probability of being stressed),
        "confidence":  float (0-1, distance from decision boundary)
    }
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
import librosa
from scipy import signal as scipy_signal

# ── Load config ───────────────────────────────────────────────
_DIR    = os.path.dirname(os.path.abspath(__file__))
_CONFIG = json.load(open(os.path.join(_DIR, "config.json")))

AUDIO_DIM   = _CONFIG["audio_dim"]
TEXT_DIM    = _CONFIG["text_dim"]
HRV_DIM     = _CONFIG["hrv_dim"]
PROJ_DIM    = _CONFIG["proj_dim"]
FUSION_DIM  = _CONFIG["fusion_dim"]
SR          = _CONFIG["sample_rate"]
MAX_AUDIO   = _CONFIG["max_audio_len"]
ECG_FS      = _CONFIG["ecg_fs"]
LABELS      = {int(k): v for k, v in _CONFIG["labels"].items()}


# ── Model definition (must match training) ───────────────────
class ModalityEncoder(nn.Module):
    def __init__(self, in_dim, proj_dim=PROJ_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, proj_dim*2), nn.LayerNorm(proj_dim*2), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(proj_dim*2, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(),
        )
        self.residual = nn.Linear(in_dim, proj_dim) if in_dim != proj_dim else nn.Identity()
    def forward(self, x):
        return self.net(x) + self.residual(x)

class CrossModalGate(nn.Module):
    def __init__(self, dim=PROJ_DIM):
        super().__init__()
        self.gate_a = nn.Sequential(nn.Linear(dim*2, dim), nn.Sigmoid())
        self.gate_b = nn.Sequential(nn.Linear(dim*2, dim), nn.Sigmoid())
    def forward(self, a, b):
        both = torch.cat([a, b], dim=-1)
        return a * self.gate_a(both), b * self.gate_b(both)

class DeepFusionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_enc       = ModalityEncoder(AUDIO_DIM, PROJ_DIM)
        self.text_enc        = ModalityEncoder(TEXT_DIM,  PROJ_DIM)
        self.hrv_enc         = ModalityEncoder(HRV_DIM,   PROJ_DIM)
        self.audio_text_gate = CrossModalGate(PROJ_DIM)
        self.audio_hrv_gate  = CrossModalGate(PROJ_DIM)
        self.text_hrv_gate   = CrossModalGate(PROJ_DIM)
        self.presence_emb    = nn.Embedding(8, 32)
        self.classifier = nn.Sequential(
            nn.Linear(PROJ_DIM*3 + 32, FUSION_DIM),
            nn.LayerNorm(FUSION_DIM), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(FUSION_DIM, 128),
            nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
    def forward(self, audio=None, text=None, hrv=None):
        B = (audio if audio is not None else
             text  if text  is not None else hrv).shape[0]
        device = next(self.parameters()).device
        zeros  = torch.zeros(B, PROJ_DIM, device=device)
        has_a, has_t, has_h = audio is not None, text is not None, hrv is not None
        a = self.audio_enc(audio) if has_a else zeros.clone()
        t = self.text_enc(text)   if has_t else zeros.clone()
        h = self.hrv_enc(hrv)     if has_h else zeros.clone()
        if has_a and has_t: a, t = self.audio_text_gate(a, t)
        if has_a and has_h: a, h = self.audio_hrv_gate(a, h)
        if has_t and has_h: t, h = self.text_hrv_gate(t, h)
        pres_idx = torch.tensor(
            [int(has_a)*4 + int(has_t)*2 + int(has_h)*1], device=device
        ).expand(B)
        fused = torch.cat([a, t, h, self.presence_emb(pres_idx)], dim=-1)
        return self.classifier(fused).squeeze(-1)


# ── Lazy-load helpers (models loaded on first call) ──────────
_wav2vec2_processor = None
_wav2vec2_model     = None
_roberta_tokenizer  = None
_roberta_model      = None
_fusion_model       = None
_hrv_mean           = None
_hrv_std            = None
_device             = None

def _get_device():
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device

def _load_fusion_model():
    global _fusion_model, _hrv_mean, _hrv_std
    if _fusion_model is None:
        dev = _get_device()
        _fusion_model = DeepFusionClassifier().to(dev)
        _fusion_model.load_state_dict(
            torch.load(os.path.join(_DIR, "model_weights.pt"), map_location=dev)
        )
        _fusion_model.eval()
        _hrv_mean = torch.load(os.path.join(_DIR, "hrv_mean.pt"), map_location=dev)
        _hrv_std  = torch.load(os.path.join(_DIR, "hrv_std.pt"),  map_location=dev)
    return _fusion_model

def _load_audio_models():
    global _wav2vec2_processor, _wav2vec2_model
    if _wav2vec2_model is None:
        from transformers import Wav2Vec2Model, Wav2Vec2Processor
        dev = _get_device()
        _wav2vec2_processor = Wav2Vec2Processor.from_pretrained(_CONFIG["wav2vec2_model"])
        _wav2vec2_model     = Wav2Vec2Model.from_pretrained(_CONFIG["wav2vec2_model"]).to(dev)
        _wav2vec2_model.eval()

def _load_text_models():
    global _roberta_tokenizer, _roberta_model
    if _roberta_model is None:
        from transformers import RobertaModel, RobertaTokenizer
        dev = _get_device()
        _roberta_tokenizer = RobertaTokenizer.from_pretrained(_CONFIG["roberta_model"])
        _roberta_model     = RobertaModel.from_pretrained(_CONFIG["roberta_model"]).to(dev)
        _roberta_model.eval()


def _audio_to_feat(wav_path):
    _load_audio_models()
    dev = _get_device()
    y, _ = librosa.load(wav_path, sr=SR, mono=True)
    y    = y[:MAX_AUDIO] if len(y) >= MAX_AUDIO else np.pad(y, (0, MAX_AUDIO-len(y)))
    inp  = _wav2vec2_processor([y.astype(np.float32)], sampling_rate=SR,
                                return_tensors="pt").input_values.to(dev)
    with torch.no_grad():
        feat = _wav2vec2_model(inp).last_hidden_state.mean(dim=1)
    return feat   # (1, 768)


def _text_to_feat(text):
    _load_text_models()
    dev = _get_device()
    enc = _roberta_tokenizer(str(text), max_length=128, padding=True,
                              truncation=True, return_tensors="pt")
    enc = {k: v.to(dev) for k, v in enc.items()}
    with torch.no_grad():
        feat = _roberta_model(**enc).last_hidden_state[:, 0, :]
    return feat   # (1, 768)


def _ecg_to_hrv_feat(ecg_array, fs=ECG_FS):
    """Extract HRV features from a raw ECG numpy array."""
    try:
        import neurokit2 as nk
        _, info = nk.ecg_peaks(ecg_array, sampling_rate=fs, method="pantompkins1985")
        r_peaks = info["ECG_R_Peaks"]
        if len(r_peaks) < 4:
            return None
        rr_ms   = np.diff(r_peaks) / fs * 1000.0
        sdnn    = np.std(rr_ms, ddof=1)
        rmssd   = np.sqrt(np.mean(np.diff(rr_ms)**2))
        mean_rr = np.mean(rr_ms)
        pnn50   = np.sum(np.abs(np.diff(rr_ms)) > 50) / len(rr_ms) * 100
        pnn20   = np.sum(np.abs(np.diff(rr_ms)) > 20) / len(rr_ms) * 100
        hr      = 60000.0 / rr_ms
        t_rr    = np.cumsum(rr_ms) / 1000.0
        t_u     = np.arange(t_rr[0], t_rr[-1], 0.25)
        rr_i    = np.interp(t_u, t_rr, rr_ms)
        f, psd  = scipy_signal.welch(rr_i, fs=4.0, nperseg=min(256, len(rr_i)))
        lf  = np.trapz(psd[(f>=0.04)&(f<0.15)],  f[(f>=0.04)&(f<0.15)])
        hf  = np.trapz(psd[(f>=0.15)&(f<0.40)],  f[(f>=0.15)&(f<0.40)])
        vlf = np.trapz(psd[(f>=0.003)&(f<0.04)], f[(f>=0.003)&(f<0.04)])
        sd1 = np.std(np.diff(rr_ms) / np.sqrt(2), ddof=1)
        sd2 = np.sqrt(max(0, 2*sdnn**2 - 0.5*np.std(np.diff(rr_ms), ddof=1)**2))
        feats = np.array([
            mean_rr, sdnn, rmssd, pnn50, pnn20,
            np.mean(hr), np.std(hr, ddof=1), np.min(hr), np.max(hr),
            lf, hf, lf/(hf+1e-10), vlf, lf+hf+vlf,
            sd1, sd2, sd1/(sd2+1e-10), 0.0,
            sdnn/(mean_rr+1e-10)*100,
            np.percentile(rr_ms,75)-np.percentile(rr_ms,25)
        ], dtype=np.float32)
        feats = np.nan_to_num(np.clip(feats, -1e6, 1e6))
        dev   = _get_device()
        feat_t = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(dev)
        return (feat_t - _hrv_mean) / _hrv_std
    except Exception as e:
        print(f"HRV extraction failed: {e}")
        return None


def _format_result(logit):
    prob  = torch.sigmoid(logit).item()
    label = LABELS[int(prob > 0.5)]
    conf  = abs(prob - 0.5) * 2   # 0=uncertain, 1=very confident
    return {"label": label, "probability": round(prob, 4), "confidence": round(conf, 4)}


# ── Public API ────────────────────────────────────────────────
def predict_speech(wav_path: str, transcript: str) -> dict:
    """Predict stress from a speech recording + its transcript."""
    m    = _load_fusion_model()
    dev  = _get_device()
    a    = _audio_to_feat(wav_path)
    t    = _text_to_feat(transcript)
    with torch.no_grad():
        logit = m(audio=a, text=t, hrv=None)
    return _format_result(logit)


def predict_hrv(ecg_array: np.ndarray, fs: int = ECG_FS) -> dict:
    """Predict stress from a raw ECG numpy array (float32, at fs Hz)."""
    _load_fusion_model()
    h = _ecg_to_hrv_feat(ecg_array, fs=fs)
    if h is None:
        return {"label": "unknown", "probability": None,
                "confidence": None, "error": "Not enough R-peaks detected"}
    m = _load_fusion_model()
    with torch.no_grad():
        logit = m(audio=None, text=None, hrv=h)
    return _format_result(logit)


def predict_fusion(wav_path: str, transcript: str, ecg_array: np.ndarray,
                   fs: int = ECG_FS) -> dict:
    """Predict stress using all three modalities."""
    _load_fusion_model()
    dev = _get_device()
    a   = _audio_to_feat(wav_path)
    t   = _text_to_feat(transcript)
    h   = _ecg_to_hrv_feat(ecg_array, fs=fs)
    m   = _load_fusion_model()
    with torch.no_grad():
        logit = m(audio=a, text=t, hrv=h)
    return _format_result(logit)


if __name__ == "__main__":
    print("Stress Inference Module")
    print("Config:", json.dumps(_CONFIG["best_val_metrics"], indent=2))
'''

with open(f"{SAVE_DIR}/stress_inference.py", "w") as f:
    f.write(inference_code)

print("✓ Inference script →", f"{SAVE_DIR}/stress_inference.py")


# ─────────────────────────────────────────────────────────────
# 5. Verify the save — reload weights and run a quick check
# ─────────────────────────────────────────────────────────────
print("\n── Verification ──")

# Reload weights into a fresh model instance
test_model = DeepFusionClassifier().to(device)
test_model.load_state_dict(torch.load(f"{SAVE_DIR}/model_weights.pt", map_location=device))
test_model.eval()

# Run one forward pass on val data
with torch.no_grad():
    out_i = test_model(audio=ia_val[:8], text=it_val[:8])
    out_w = test_model(hrv=wh_val[:8])

print(f"  Speech branch output shape : {out_i.shape}  ✓")
print(f"  HRV branch output shape    : {out_w.shape}  ✓")
print(f"  Speech probs (first 8)     : {out_i.sigmoid().cpu().numpy().round(3)}")
print(f"  HRV probs    (first 8)     : {out_w.sigmoid().cpu().numpy().round(3)}")
del test_model


# ─────────────────────────────────────────────────────────────
# 6. Print saved file summary
# ─────────────────────────────────────────────────────────────
print(f"\n── Saved to '{SAVE_DIR}/' ──")
total_mb = 0
for fname in sorted(os.listdir(SAVE_DIR)):
    mb = os.path.getsize(os.path.join(SAVE_DIR, fname)) / 1e6
    total_mb += mb
    print(f"  {fname:<30} {mb:>7.1f} MB")
print(f"  {'TOTAL':<30} {total_mb:>7.1f} MB")

print(f"""
Model saved successfully ✓

To use in another notebook or script:
    import sys
    sys.path.append("/path/to/{SAVE_DIR}")
    from stress_inference import predict_speech, predict_hrv, predict_fusion

    # Speech only
    result = predict_speech("audio.wav", "I can't handle this anymore")
    print(result)  # {{'label': 'stressed', 'probability': 0.87, 'confidence': 0.74}}

    # HRV only
    result = predict_hrv(ecg_numpy_array)

    # Full fusion
    result = predict_fusion("audio.wav", "transcript", ecg_numpy_array)
""")


get_ipython().getoutput("zip -r outputs.zip /kaggle/working")




