# Real-Time Multimodal Stress Detection

A stress classifier that reads three signals — speech audio, the transcript of that speech, and
heart rate variability — and still works when only some of them are available.

The obstacle this project is built around: no public dataset captures speech and physiology
together at the scale deep learning needs. IEMOCAP has audio and transcripts but no physiological
recordings; WESAD has clean physiological signals but no speech. Their samples cannot be aligned,
so ordinary fusion, which expects every modality present in every training example, does not apply.

The approach is **modality-conditional training**: each forward pass uses only the modalities that
sample actually has, while a single shared set of weights is updated from both datasets. IEMOCAP
samples go through the audio and text encoders, WESAD windows through the HRV encoder. At inference
the model accepts any non-empty subset of `{audio, text, HRV}`.

## How the model works

| Stage | What happens |
|---|---|
| Upstream encoders | `wav2vec2-base` (768-d, mean-pooled) and `roberta-base` (768-d CLS), both frozen. HRV is a 20-feature vector from a signal-processing pipeline — time-domain, frequency-domain, Poincaré and morphological. |
| Modality encoders | Each stream is projected into a shared 256-d space by a two-layer residual block. |
| Cross-modal gating | For each present pair, element-wise sigmoid gates let one modality amplify or suppress dimensions of the other. |
| Presence embedding | A learned 32-d vector encodes which modalities were supplied, so the classifier can apply different decision boundaries per operating mode. |
| Classifier | Two-layer MLP over the concatenated representation, producing one logit. |

![Architecture: speech audio through wav2vec2, transcript text through RoBERTa and HRV features from R-peak detection, each through a modality encoder, then pairwise cross-modal gating, concatenation and a classifier](docs/architecture.png)

Modality dropout (p = 0.3) during training forces all seven non-empty subsets to stay calibrated.
Freezing the upstream transformers keeps the trainable model at **2.08 M parameters**, small
enough for one consumer GPU, and lets the audio and text features be cached to disk beforehand.

## Results

Macro-F1 and accuracy on the validation split, as recorded in `inference/config.json`:

| Branch | Modalities | Macro-F1 | Accuracy |
|---|---|---|---|
| IEMOCAP | audio + text | 78.75% | 80.16% |
| WESAD | HRV | 85.48% | 86.62% |
| Combined | — | 82.12% | — |

Ablations reported in the write-up: removing the presence embedding costs about 2.5 points of
combined F1, and removing modality dropout costs the IEMOCAP branch 3–4 points when it is then run
on its own.

## What is in here

```
notebooks/wesad_hrv.ipynb     WESAD wrist BVP → HRV windows → labels, with a sequence model
                              and stratified cross-validation
training/train_fusion.py      Feature caching (wav2vec2, RoBERTa) and the fusion training loop
inference/stress_inference.py The model definition and predict_speech / predict_hrv / predict_fusion
inference/config.json         Dimensions, the 20 HRV feature names, and the recorded metrics
watch/                        watchOS app that reads heart rate from HealthKit and posts it
server/                       Flask endpoint that receives those readings. `final.py` currently
                              labels a reading by thresholding BPM; the trained model in
                              `inference/` is what it is meant to call
```

## What was run, and by whom

The HRV path was validated by **Ayana Kumar** on an Apple Watch, building and running the watchOS
app from Xcode on her own machine: HealthKit readings stream from the watch to the local Flask
endpoint and come back with a response, once every four seconds. The WESAD side of the model is
also her work.

The speech and text path was validated separately by another member of the team, against IEMOCAP.

## Scope

- The three-modality path has no labelled data to be scored on. No dataset carries speech and
  physiology for the same person at the same moment — that absence is the premise of the project —
  so the two branches are each evaluated on their own dataset.
- Stress labels are derived rather than measured: IEMOCAP emotions are mapped by arousal and
  valence, WESAD uses its protocol conditions with the meditation phase excluded. The split is
  stratified by label rather than by subject.
- A student research project, not a medical device.

## Running it

Python 3.10+ and PyTorch.

```bash
pip install -r requirements.txt
```

`inference/stress_inference.py` loads `model_weights.pt`, `hrv_mean.pt` and `hrv_std.pt` from
beside itself. Weights are kept out of version control, so add them there before running inference.

The datasets are obtained from their own maintainers; neither is redistributed here. Set the
IEMOCAP path at the top of `training/train_fusion.py`, and point the WESAD notebook at the
per-subject `.pkl` files.

For the live path, run `server/server.py`, then build the watch app in Xcode and set the endpoint
address in `watch/ContentView.swift` to your machine on the same network.

## Team

Joint work of, and jointly owned by, four authors: Ayana Kumar, Kriti Mathur, Sneha Negi and
Yashaswini Sharma.

## References

Busso et al. (2008), *IEMOCAP: Interactive Emotional Dyadic Motion Capture Database*.
Schmidt et al. (2018), *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection*.
