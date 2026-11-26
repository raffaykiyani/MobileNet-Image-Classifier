# MobileNet Image Classifier (Android / TensorFlow Lite)

A small Java Android application that lets the user select a photo and runs an ImageNet classifier locally using the TFLite Interpreter.

## Model prerequisite
Place a compatible MobileNetV2 `.tflite` file as `app/src/main/assets/model.tflite`. Expected input is `[1,224,224,3]` float32 RGB normalized to `[-1,1]`, and output is `[1,1001]`. A model with different tensor dimensions or normalization will need matching preprocessing code.

Suggested model source: https://storage.googleapis.com/tfweb/litertjs_demo_models/mobilenetv2/torchvision_mobilenet_v2.tflite (verify compatibility before use). This package could not download the model binary because network access was unavailable.

## Run
1. Open this folder in Android Studio.
2. Let Gradle sync.
3. Add the model binary to `app/src/main/assets/`.
4. Run on Android 6.0+ device or emulator.
5. Tap Choose Image and select an image.

## Features
- Image picker
- Bitmap resize and RGB normalization
- TFLite Interpreter inference on-device
- Top-five class indices and probability percentages

## Attribution
Starting/reference repository required by the assignment: https://github.com/Uzair390-Del/NumberGuessingAppTflite
This project package is an independent example and the provided repository was not cloned/inspected in this environment. Review that repository in Android Studio and document verified observations/screenshots before submitting.
