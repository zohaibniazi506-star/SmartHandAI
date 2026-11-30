# SmartHandAI
## Webcam-Based ASL Alphabet and Digit Recognition
### Final Semester Project Report

**Submitted by:** [Student name]  
**Course / section:** [Course name and section]  
**Department / institution:** [Department and institution]  
**Supervisor:** [Supervisor name]  
**Submission date:** [Submission date]  

---

## Abstract

This project presents SmartHandAI, a webcam-based prototype for recognizing American Sign Language (ASL) alphabet handshapes and individual digits, then composing a letter-by-letter text message. The system uses MediaPipe Hand Landmarker to locate a hand and create a crop, and a fine-tuned YOLO11n image-classification model to predict one of 36 labels: A–Z and 0–9. A temporal stabilizer reduces rapid changes in predictions, while a text buffer supports repeated letters, spaces, undo, and clearing. A custom OpenCV dashboard displays the live camera preview, predicted sign, confidence score, message, frame rate, and controls. J and Z are handled by an experimental fingertip-motion heuristic and are not validated to the same level as static classes.

The classifier was trained on a prepared ASL-HG dataset containing 35,404 unique images after exact duplicate removal. Participants P1–P7 were assigned to training, P8 to validation, and P9–P10 to testing. On the 7,076-image participant-held-out test split, the recorded YOLO model achieved 83.04% top-1 and 98.63% top-5 accuracy. However, the existing held-out webcam crop evaluation achieved 30.6% top-1 accuracy, indicating weak transfer from prepared dataset images to the project’s webcam conditions. The system therefore demonstrates an end-to-end recognition prototype, not a production-ready ASL translator. Further work should focus on improving target-camera data coverage, per-class performance, and temporal evaluation for J and Z.

**Keywords:** American Sign Language, hand gesture recognition, computer vision, MediaPipe, YOLO classification, fingerspelling, webcam.

## 1. Executive summary

SmartHandAI is a Python desktop prototype that uses a webcam to identify one visible hand, classify its cropped handshape, and display a live letter-by-letter message. The intended recognition set is the 26 ASL alphabet labels and the ten individual digit labels (0–9).

The current application combines MediaPipe hand landmarks [2] with a YOLO11n classification checkpoint [3]. It smooths frame predictions, requires brief agreement before showing a new label, and provides a fingerspelling buffer with editing controls. J and Z are handled by a separate experimental fingertip-motion heuristic rather than by a validated sequence model.

The project has moved beyond a basic hand-detection demo: the data-preparation pipeline, a fine-tuned classifier, webcam inference, a capture utility, a dashboard, and regression tests are present. However, the current result is not yet a reliable sign-language communication system. The model achieved **83.04% top-1 accuracy** on the held-out ASL-HG participant test split, but only **30.6% top-1 accuracy** on the project’s held-out webcam crops. This gap shows that performance on the prepared dataset does not yet transfer well to the intended webcam use.

## 2. Project goals and scope

### Intended goals

- Detect and crop a hand from a webcam frame.
- Recognize static ASL alphabet handshapes and individual digits.
- Reduce flickering predictions sufficiently to make live use legible.
- Append recognized letters to an editable text buffer for fingerspelling.
- Explore recognition of motion-based letters J and Z.
- Collect additional labeled webcam examples and evaluate the system separately from training.

### Current scope boundaries

- The application recognizes individual static handshape labels; it does **not** translate ASL sentences, facial expressions, grammar, or continuous signing.
- The digit classes are individual labels 0–9, not general ASL number phrases or numbers such as 11–30.
- The prototype does not currently convert the text buffer to speech.
- A correct-looking letter sequence is not guaranteed to be a correct word; there is no language model or word correction.

## 3. System design

The main live flow is:

1. Open a webcam. On Windows, the shared camera helper tries camera indices 0, 1, and 2, using DirectShow before OpenCV’s default backend.
2. Mirror each frame and pass it to MediaPipe Hand Landmarker in video mode.
3. Use the first detected hand’s landmarks to create a padded, square crop.
4. Run the default YOLO classification checkpoint on the crop using CPU inference.
5. Smooth the class probabilities and require repeated agreement before displaying a changed label. The configured display threshold is 70%.
6. Add stable static letters to the fingerspelling buffer. A repeated same letter requires the hand to leave view for about half a second.
7. Independently inspect fingertip traces for a rough J-like or Z-like movement.
8. Render the camera view, current prediction, confidence, message, FPS, and controls in an OpenCV dashboard.

The application has a fallback HOG/ExtraTrees classifier option, but the README says that option requires creating the HOG model first. The default live model is the YOLO checkpoint.

### Main components

| Component | Role |
|---|---|
| [`src/main.py`](src/main.py) | Webcam loop, MediaPipe setup, hand crop, classifier loading/inference, prediction stabilization, and UI integration. |
| [`src/image_model.py`](src/image_model.py) | Image loading and HOG feature extraction for the earlier classifier and baseline. |
| [`src/fingerspelling.py`](src/fingerspelling.py) | Text buffer, duplicate-letter release behavior, and experimental J/Z fingertip-trace matching. |
| [`src/ui.py`](src/ui.py) | OpenCV dashboard layout, display cards, buttons, and mouse hit testing. |
| [`src/camera.py`](src/camera.py) | Shared camera discovery and camera-failure guidance. |
| [`src/collect_asl_webcam.py`](src/collect_asl_webcam.py) | Locally stores labeled, MediaPipe-cropped webcam images and a CSV manifest. |
| [`src/prepare_yolo_dataset.py`](src/prepare_yolo_dataset.py) | Builds a duplicate-filtered participant-separated YOLO classification dataset from the ASL-HG archive. |
| [`src/train_yolo_classifier.py`](src/train_yolo_classifier.py) | Fine-tunes YOLO, runs a HOG/ExtraTrees comparison, and evaluates the held-out ASL-HG test split. |
| [`tests/test_image_model.py`](tests/test_image_model.py) | Unit and regression tests for image-model utilities and related application behavior. |

## 4. Data and model

### Prepared ASL-HG dataset

The workspace contains the original ASL-HG ZIP archive and a prepared image-classification dataset in [`asl_hg_yolo_dataset/`](asl_hg_yolo_dataset). Its `dataset_report.json` records:

- 36 labels: A–Z and 0–9.
- 36,000 source images.
- 35,404 retained images after removing 596 byte-identical duplicates.
- Participant-separated allocation: P1–P7 for training, P8 for validation, and P9–P10 for testing.
- Train: 24,757 images; validation: 3,571 images; test: 7,076 images.
- All 36 labels are present in each split.

The preparation script preserves the source archive, records image provenance and duplicates in a manifest, and refuses to overwrite an existing output directory. This is a classification dataset, not an object-detection dataset; its images do not contain bounding-box annotations.

### Trained model and recorded dataset evaluation

The existing run is in [`runs/classify/asl_hg_yolo11n_20261123_205616/`](runs/classify/asl_hg_yolo11n_20261123_205616). Its recorded configuration says it fine-tuned pretrained `yolo11n-cls.pt` for 10 epochs, using 160-pixel images, batch size 16, and CPU. The model-selection split was participant P8; the final dataset evaluation used P9–P10.

The source ASL-HG collection describes 36,000 images across the same 36 labels, created by ten volunteers. The project pipeline creates its own explicit participant-level train, validation, and test allocation from participant identifiers, rather than relying on random image-level splitting [1].

| Model | Held-out samples | Top-1 accuracy | Top-5 accuracy |
|---|---:|---:|---:|
| Fine-tuned YOLO11n classification | 7,076 | 83.04% | 98.63% |
| HOG + ExtraTrees baseline | 7,076 | 78.48% | 98.88% |

These are results on the prepared ASL-HG test images, not expected webcam accuracy. Top-5 accuracy means the correct class was somewhere among five predictions; it is not exact top-1 recognition. The per-class results also show substantial weaknesses. In the recorded YOLO test report, class N had 34 correct out of 195 (17.44%), while classes 1, 2, 6, F, I, R, S, T, and V were also near or below 50%. The high aggregate figure therefore should not be read as uniform performance across all labels.

### Webcam and video data

- The webcam collector defaults to a separate `test` split and writes timestamp/frame metadata to a manifest. Captures are saved locally and are not added to training automatically.
- The session [`webcam_asl_captures/test/20261125_222929/`](webcam_asl_captures/test/20261125_222929) is a held-out evaluation session with 546 crops. Its recorded top-1 accuracy was **30.6%**. It must remain out of training and validation.
- The uploaded videos are present in the workspace: `ASL Alphabets.mp4`, `ASL Alphabets 2.mp4`, `ASL Numbers.mp4`, and `ASL Numbers 2.mp4`.
- The pilot crop manifests are [`video_asl_pilot/manifest.csv`](video_asl_pilot/manifest.csv) and [`video_asl_pilot/additional_manifest.csv`](video_asl_pilot/additional_manifest.csv). The additional manifest contains 25 visually reviewed crops and records 4 correct top-1 matches (16%). This is a small diagnostic sample, not a statistically reliable benchmark.
- The reviewed additional pilot did not contain a clear zero example. J and Z were excluded as still crops because they require movement; unclear Q and X candidates were also excluded.

### Dataset limitations and interpretation

- ASL-HG gives useful static class coverage, but still images cannot train a temporal J/Z recognizer.
- Dataset and webcam capture conditions differ. Hand position, camera viewpoint, lighting, background, signer variation, and crop composition can all affect transfer.
- The ASL-HG “0” gesture needs to be checked against the exact gesture convention intended for this app. Alphabet O and the digit zero should not be assumed interchangeable.
- Potential complementary datasets such as FSboard may help with natural temporal fingerspelling, but their phrase-level sequences need segmentation/alignment before they can directly train this app’s isolated-label workflow.
- Any external dataset must be reviewed for license, consent, attribution, and permitted use before redistribution or product use.

## 5. User interface and fingerspelling behavior

The application keeps the OpenCV webcam window and adds a dashboard containing:

- Live camera preview and hand crop outline.
- Current sign and confidence display.
- A short message buffer.
- FPS display and a motion-status prompt.
- Clickable Space, Undo, Clear, and Exit controls.

Keyboard shortcuts are Space, Backspace, C, and Q/Esc. Stable static letters are appended once; the same letter can be entered again after the hand is absent for about 0.5 seconds. J and Z are appended only when the heuristic motion recognizer observes a matching trace. The heuristic should be considered an experiment; it has not been validated across a diverse set of signers and recording conditions.

The confidence percentage is the model/stabilizer output. It is not a calibrated probability that the displayed sign is correct. The interface should therefore be treated as an assistive prototype that requires the user to verify its output.

## 6. Verification completed

The last recorded project validation reported:

- 24 unit tests passed.
- No Pylance problems in the main webcam, UI, fingerspelling, and test files checked.
- Dashboard output was rendered and visually inspected.
- The webcam app initialized and ran for over 40 seconds after a runtime bug in the J/Z trace code was fixed.
- A regression test was added for that deque-handling bug.

These checks support the tested code paths, but they do not prove the system is bug-free, accurately recognizes every signer, or is production-ready. No new training was performed as part of the later UI/runtime-fix work.

## 7. Current stage

| Area | Status |
|---|---|
| Webcam hand detection and static classifier integration | Implemented |
| ASL-HG 36-class data preparation and participant splits | Implemented; prepared data is present |
| Initial fine-tuned YOLO baseline | Trained; saved checkpoint and evaluation reports are present |
| Live prediction smoothing and confidence threshold | Implemented |
| Letter-by-letter text buffer and editing controls | Implemented |
| Dashboard and mouse/keyboard controls | Implemented |
| Webcam dataset collection utility | Implemented; collection and label review remain ongoing tasks |
| Target-webcam generalization | Not sufficient yet; held-out webcam score is low |
| J/Z movement recognition | Experimental heuristic; not adequately validated |
| Continuous ASL translation / sentence understanding | Not implemented |
| Final model training and release readiness | Not complete |

**Overall assessment:** the software prototype and an initial model-training cycle exist. The project is now primarily in the data-quality, model-generalization, and evaluation stage—not at a point where training is the only remaining work.

## 8. Recommended next steps

1. **Define the labels.** Document exactly what gesture represents digit 0 and confirm that all other digit labels follow the intended convention.
2. **Preserve evaluation sets.** Keep the existing 546-crop webcam test session and the participant-held-out ASL-HG test split out of all training and model selection.
3. **Analyze errors by class and capture condition.** Review confusion matrices and misclassified webcam examples, particularly classes with low held-out accuracy.
4. **Collect representative training examples.** Use separate training sessions with correct labels, multiple signers where possible, and variation in camera, lighting, position, and backgrounds. Avoid adjacent-frame leakage if video frames are sampled.
5. **Add temporal data for J/Z.** Capture complete movement sequences with signer-separated splits; do not treat a still frame as a complete motion example.
6. **Train and tune on training/validation data only.** Compare alternatives and verify class balance without repeatedly selecting models against the test set.
7. **Evaluate on locked test sets.** Report overall and per-class top-1 accuracy, confusion matrices, and results on a new representative webcam test set.
8. **Run live usability checks.** Confirm that the controls, repeated-letter behavior, and recognition workflow are understandable and usable with real signing.
9. **Review legacy data folders.** The active ASL classifier documentation says WLASL is not part of the application, but a `dataset/WLASL-100/` directory remains in the workspace. Check whether it is still needed before any cleanup.

## 9. Conclusion

SmartHandAI delivers a complete initial workflow for webcam hand detection, static ASL alphabet/digit classification, prediction stabilization, letter-by-letter text entry, and basic message editing. It also includes a reproducible dataset-preparation path, participant-separated model evaluation, a local webcam data collector, and regression tests. These are meaningful outcomes for a semester prototype.

The evaluation also identifies the main unresolved engineering challenge: generalization. The saved YOLO checkpoint performs considerably better on the prepared ASL-HG participant test split than on the project’s held-out webcam crops. The overall test-set score also hides uneven class-wise performance. The prototype should therefore be demonstrated with these limitations clearly stated, and its displayed output should be verified by a user rather than treated as guaranteed transcription.

In conclusion, the project establishes a working foundation and baseline for static ASL handshape recognition, but it does not yet provide dependable real-world recognition across users and environments. J/Z remain experimental, and continuous signing or sentence translation is outside the delivered scope. The next development phase should prioritize representative labeled data, per-class error reduction, and evaluation on untouched webcam recordings.

## 10. References

1. Mendeley Data, “ASL-HG: American Sign Language Hand Gesture Image Dataset,” version 1. DOI: [10.17632/j4y5w2c8w9.1](https://doi.org/10.17632/j4y5w2c8w9.1). Dataset description and provenance.
2. Google AI Edge, “Hand Landmarker guide.” [https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker). Accessed 26 November 2026.
3. Ultralytics, “Image Classification.” [https://docs.ultralytics.com/tasks/classify/](https://docs.ultralytics.com/tasks/classify/). Accessed 26 November 2026.
4. SmartHandAI project artifacts: [`README.md`](README.md), prepared dataset report and manifest in [`asl_hg_yolo_dataset/`](asl_hg_yolo_dataset), and saved training/evaluation outputs in [`runs/classify/asl_hg_yolo11n_20261123_205616/`](runs/classify/asl_hg_yolo11n_20261123_205616). Accessed 26 November 2026.

## Appendix A. Running the application

From PowerShell in the project directory:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe src\main.py
```

The default app expects `models/hand_landmarker.task` and the YOLO weights at `runs/classify/asl_hg_yolo11n_20261123_205616/weights/best.pt`.

To run the recorded unit test suite:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

See [`README.md`](README.md) for dataset setup, training commands, webcam capture instructions, controls, and additional implementation notes.
