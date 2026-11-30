# CARE-Net: Does word-level speech recognition confidence help multimodal emotion recognition?

Code for the paper

> Sunil Kumar V. *Does Word-Level Speech Recognition Confidence Help Multimodal Emotion Recognition? A Controlled Study with CARE-Net.* Submitted to the Journal of Intelligent Information Systems (Springer), 2026.

CARE-Net aligns text, voice and face features to every word recognized by Whisper large-v3, gates voice and face evidence per word with the recognizer's confidence, masks uncertain words during training, and distils a teacher that reads human transcripts. The paper compares it with ten fusion baselines on MELD, IEMOCAP and CMU-MOSI, gives the strongest baselines the same teacher losses, ablates every confidence component, replaces confidence by oracle error labels, and stress-tests the recognizer up to 87% word error rate. The main finding is negative: with this design, word-level recognition confidence gives no reliable accuracy gain, and an utterance-level confidence weight is a strong, cheaper baseline.

## What is (and is not) in this repository

* All notebooks used for the paper, in the order they were run.
* **No data, features, transcripts or trained models.** IEMOCAP is distributed under a licence that does not allow redistribution of the data or of anything derived from it, so nothing from any corpus is included. You need to obtain the corpora yourself (below).

## Requirements

* Python 3.11, PyTorch with a CUDA GPU (all fusion models in the paper were trained on one NVIDIA RTX 3090, 24 GB). The MELD feature notebooks also run on Intel GPUs (PyTorch XPU) or the CPU; they pick the device automatically.
* `ffmpeg` on the path.
* `pip install -r requirements.txt`

The notebooks work in `~/CARE` (the MELD notebooks also accept a `CARE_ROOT` environment variable). If you need an HTTP proxy, set `HTTPS_PROXY`; the notebooks use it when present.

## Data

| Corpus | Where to get it | Folder |
|---|---|---|
| MELD | https://github.com/declare-lab/MELD (raw videos and CSV files) | `~/CARE/data/meld` |
| CMU-MOSI | CMU Multimodal SDK, https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK | `~/CARE/data/mosi` |
| IEMOCAP | request a licence from SAIL, University of Southern California, https://sail.usc.edu/iemocap/ | `~/CARE/data/iemocap` |

`CARE_00_setup` downloads MELD. For IEMOCAP, put the released archive `IEMOCAP_full_release.tar.gz` in `~/CARE/data/iemocap/`; `CARE_I1_iemocap_features` extracts it.

## Run order and what each notebook produces

| Notebook | Purpose | Paper |
|---|---|---|
| `CARE_00_setup` | MELD download, index, 16 kHz audio | Sect. 4.1 |
| `CARE_01a_transcribe` | Whisper transcription, word times and confidence (MELD) | Sect. 3.2, Table 1 |
| `CARE_01b_gate` | Text-only models on human vs. Whisper transcripts (MELD) | Table 1 |
| `CARE_02a_voice_face` | WavLM and face features, word pooling (MELD) | Sect. 3.3 |
| `CARE_02b_text`, `CARE_02c_student` | RoBERTa teacher and cross-fitted text students (MELD) | Sect. 3.8 |
| `CARE_03v3_models` | Development-set choice of the CARE-Net configuration (MELD) | Sect. 4.4 |
| `CARE_E1_meld` | MELD: CARE-Net, ten baselines, equal teacher losses, ablations, no-confidence and oracle variants, human-text upper bound, statistics | Tables 2, 4, 5, 11 |
| `CARE_I1_iemocap_features` | IEMOCAP index, Whisper, features, text students | Sect. 4.1, Table 1 |
| `CARE_I2_iemocap_models` | IEMOCAP main comparison | Table 3 |
| `CARE_S1_iemocap_stress`, `CARE_S2_iemocap_noise` | IEMOCAP stress tests (smaller Whispers, added noise) | Table 7, Fig. 2 |
| `CARE_E2_iemocap` | IEMOCAP: equal teacher losses, ablations, the -10 dB comparison, no-confidence and oracle variants, human-text upper bound, statistics | Tables 4, 5, 8, 11 |
| `CARE_M1_mosi_server` | CMU-MOSI index, Whisper, features, text students | Table 1 |
| `CARE_M2b_mosi_models` | CMU-MOSI main comparison and ablations | Table 6, Online Resource 1 |
| `CARE_S3_mosi_noise` | CMU-MOSI stress test | Table 9 |
| `CARE_E4_confidence` | Whisper confidence as an error detector; gate response to errors | Table 10, Sect. 5.9 |

Every notebook is restart-safe: finished steps and finished training runs are skipped when a notebook is run again. Results are appended to `results.jsonl` files in each corpus folder.

## Reproducibility notes

* Seeds 0-4 fix data order, initialization and dropout; GPU kernels are not forced to be deterministic, so individual runs can differ slightly between machines (an earlier MELD run on an Intel GPU gave CARE-Net 0.7 points more than the RTX 3090 run reported in the paper).
* Learning rates are chosen per model on the development set; all CARE-Net settings were fixed on MELD and reused unchanged.
* Pretrained checkpoints, thresholds and all training settings are listed in Online Resource 1 of the paper.

## Citation

```
@article{kumarv2026carenet,
  author  = {Sunil Kumar V},
  title   = {Does Word-Level Speech Recognition Confidence Help Multimodal Emotion Recognition? A Controlled Study with {CARE-Net}},
  journal = {Journal of Intelligent Information Systems},
  note    = {Submitted},
  year    = {2026}
}
```

## Licence

Code: MIT (see `LICENSE`). The corpora keep their own licences.
