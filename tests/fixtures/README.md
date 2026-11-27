# Stage classifier regression features

`stage_classifier_features.npz` contains three 1000-dimensional `float32`
feature vectors produced by the packaged frozen MobileNetV2 ONNX backbone:

- `champion_select_false_positive`
- `result_false_positive`
- `real_loading`

The original Discord/game screenshots are intentionally not distributed because
they contain player names. These feature vectors contain no screenshot pixels,
OCR text, Discord identifiers, or credentials. They validate the activated
`loading` / `not_loading` head, while `test_portable_model_files_are_present`
separately runs the ONNX backbone on a generated solid-colour image.

When replacing the frozen backbone, regenerate this fixture from reviewed local
frames and confirm that no original images are copied into the repository.

