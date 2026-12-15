"""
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
