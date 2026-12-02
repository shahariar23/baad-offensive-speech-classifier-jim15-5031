# BAAD Offensive Speech Classifier

Bengali offensive word classifier trained on the Bangla Abusive Audio Dataset (BAAD) using `SpeechClassifier` (`Wav2Vec2Model` / `WavLMModel` + 2-layer MLP head).

## Notebooks

- `BAAD_Offensive_Speech_Classifier.ipynb`: full pipeline (metadata alignment, 16 kHz preprocessing, speaker-independent split, `MFCCConvBaseline`, `facebook/wav2vec2-large-xlsr-53` training, model export, and `silero_vad` continuous-audio scan).
- `train_backbone.ipynb`: trains one selected backbone (`xlsr53`, `indicwav2vec`, or `wavlm`) and exports artifacts for the BAAD-Sense server.
- `audio_eval.ipynb`: evaluates `exported_model/` on `checkpoints/split_test.csv`, writes `audio_test_results.csv`, and saves confusion-matrix and per-class F1 PNG plots.

## Expected Data Paths

- `Bangla Abusive Audio Dataset (BAAD)/BAAD/<word_folder>/audio<N>.wav`
- `Metadata/BAAD_Speaker_Information_WordWise.xlsx`
- `data/noise/` (optional `.wav`/`.mp3` files for `AddBackgroundNoise`)
- `NotoSerifBengali.ttf` (optional in working dir for Bengali plot labels in `audio_eval.ipynb`)

Aligned dataset in code output: 3,446 clips, 73 classes, 60 speakers, split by `speaker_id` into 2,736 train (48 speakers), 409 val (6 speakers), and 301 test clips (6 speakers) under `checkpoints/`.

## Run

1. Run `BAAD_Offensive_Speech_Classifier.ipynb` or set `BACKBONE` (`"xlsr53"`, `"indicwav2vec"`, or `"wavlm"`) in `train_backbone.ipynb` and run all cells.
2. Run `audio_eval.ipynb` to evaluate `exported_model/` on `checkpoints/split_test.csv`.

Packages: `torch`, `transformers`, `librosa`, `soundfile`, `audiomentations`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `silero-vad`.

Exports are written to `exported_model/` (`xlsr53`), `exported_model_indic/` (`indicwav2vec`), or `exported_model_wavlm/` (`wavlm`) with `backbone/`, `backbone/feature_extractor/`, `classifier_head.pt`, `label_decoder.json`, `metadata.json`, and `model_meta.json`.

## Results in Notebook Outputs (301 Test Clips)

- `MFCCConvBaseline` (40 MFCCs): test accuracy `0.093`, macro-F1 `0.0583`
- `facebook/wav2vec2-large-xlsr-53` (`v2`): test macro-F1 `0.9682` (`BAAD_Offensive_Speech_Classifier.ipynb`); `0.9668` accuracy (`291/301`), `0.9673` macro-F1 (`audio_eval.ipynb`)
- `arijitx/wav2vec2-xls-r-300m-bengali` (`v2`): test macro-F1 `0.9890` (`train_backbone.ipynb`)

## Owner

jim15-5031@diu.edu.bd
