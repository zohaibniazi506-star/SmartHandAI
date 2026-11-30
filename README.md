# SmartHandAI

SmartHandAI trains an image classifier for static ASL alphabet handshapes and
uses a webcam plus MediaPipe hand detection to classify a hand in real time.
The old WLASL project is not part of this application.

## Dataset setup

Download and extract the **training images** from an ASL alphabet image dataset
into `dataset/asl_alphabet_train`. The loader accepts class-folder layouts such
as:

```text
dataset/
  asl_alphabet_train/
    A/
      sample1.jpg
    B/
      sample1.jpg
    ...
    del/
    nothing/
    space/
```

It also searches common nested archive and `train/` folder layouts. Each class
folder name becomes its label. Images in a flat test folder are not used.
Every class needs at least two readable training images.

## Prepare a clean YOLO classification dataset

The ASL-HG processed archive can be prepared into a separate YOLO image
classification dataset without changing the source archive or existing
training data:

```powershell
.\venv\Scripts\python.exe src\prepare_yolo_dataset.py
```

By default, the script reads `ASL_Processed_Images.zip` from the outer
ASL-HG ZIP and creates `asl_hg_yolo_dataset/` with `train/`, `val/`, and
`test/` class folders. It assigns participants P1-P7 to training, P8 to
validation, and P9-P10 to testing, then removes exact byte-identical duplicate
copies so none can cross splits. It refuses to overwrite an existing output
directory. The output includes `manifest.csv` and `dataset_report.json`.

This output is prepared for YOLO **classification**, not object detection.
It does not include hand bounding-box labels. The held-out participants make
the evaluation more informative for unseen signers, but results still need to
be checked on real webcam footage.

## Train the pretrained YOLO classification baseline

Use the isolated YOLO environment so the existing webcam environment remains
unchanged. The training command uses the train split for fitting, P8 for
validation/model selection, and the P9-P10 test split only for the final
evaluation:

```powershell
.\.venv-yolo\Scripts\python.exe -m pip install -r requirements-yolo.txt
.\.venv-yolo\Scripts\python.exe src\train_yolo_classifier.py
```

By default, the script fine-tunes `yolo11n-cls.pt` for up to 10 epochs at
160-pixel input size on CPU. It also trains the existing HOG/ExtraTrees approach
on the same cleaned train split for comparison. YOLO downloads its pretrained
weights on the first run. Training checkpoints, per-class test metrics, and the
comparison report are stored in a unique folder under `runs/classify/`; the
test split is never used for training or validation.

The previous seven-gesture CSV data under `dataset/` is separate and is not
used by this ASL image classifier. `src/collect_data.py` belongs to that
separate seven-gesture workflow. The WLASL video dataset is unrelated and has
been removed.

## Collect labeled webcam examples

Use the webcam capture helper to save hand crops from your own camera. It uses
the same mirrored frame, MediaPipe hand detection, and crop function as the
recognizer. Captures are saved locally and are not added to training
automatically:

```powershell
.\venv\Scripts\python.exe src\collect_asl_webcam.py
```

In the capture window, press a letter or digit to select its label, hold that
handshape in view, then press Space to save a crop. Press Esc to finish.
Only detected hand crops are saved. A manifest records each image's label,
capture time, and source frame dimensions. The default output is
`webcam_asl_captures/test/<session>/`; each run creates a new session directory.
Use `--split train` only for a separate session whose images you later decide
to use for training. Do not mix test-session images into training. Collect
examples across multiple hand positions and lighting conditions, and ensure
the selected label is the sign actually being held. This tool evaluates
single-frame handshapes; motion-based signs such as J and Z are not captured as
complete motion sequences.

## Install and run

From the project directory in PowerShell:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe src\main.py
```

The webcam app uses the trained YOLO checkpoint by default:
`runs/classify/asl_hg_yolo11n_20261123_205616/weights/best.pt`. It also expects
`models/hand_landmarker.task` to be present. Run the app with
`.\venv\Scripts\python.exe src\main.py --model hog` to use the earlier
`models/asl_alphabet_model.pkl` classifier instead. That option requires
training the HOG model first with `.\venv\Scripts\python.exe src\train_model.py`.

The webcam app smooths probabilities across three frames, requires two
consecutive frames to confirm a new label, and smooths the displayed confidence.
This filters single-frame prediction spikes while allowing a stable new
handshape to appear after a few frames. A label is initially shown only when
confidence is at least 70%; otherwise the app shows "Uncertain - hold steady."
These settings improve display stability but cannot correct a consistently
wrong model prediction. The image model recognizes static handshapes; the
experimental fingerspelling layer below adds heuristic support for J and Z
motion.

## Fingerspelling prototype

The webcam app can build a text buffer from stable static letters. Each stable
letter is appended once; show a different letter to continue. To spell the
same letter twice in a row, move the hand out of view for about half a second
before showing it again. The live window includes a camera preview, sign and
confidence panel, fingerspelled message, and clickable Space, Undo, Clear, and
Exit controls. Keyboard shortcuts are Space, Backspace, C, and Q/Esc,
respectively. J and Z are appended only when the experimental MediaPipe
fingertip-motion matcher detects a J-like or Z-like trace; the static
classifier output alone does not append those letters.

This is an experimental interface, not reliable word recognition. The current
checkpoint scored 30.6% top-1 on the collected webcam-crop test session, so
incorrect letters can still be appended. The motion matcher is heuristic and
has not been validated on diverse signers, camera positions, or lighting.
Training remains paused, and the held-out webcam test session must not be used
for model fitting.

Run the lightweight preprocessing and training checks with:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```
