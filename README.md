<<<<<<< HEAD
# Human Deepfake Detection With PyTorch

This project builds a human-face deepfake detection pipeline using PyTorch. It trains two local models on a modest Hugging Face dataset and also connects a stronger pretrained Hugging Face deepfake analyzer inside the same Gradio app.

The final app can switch between:

- `Custom CNN`
- `ResNet18`
- `Hugging Face ViT` (`shunda012/vit-deepfake-detector`)
- `Pretrained EfficientNet-B0 CNN` (`Xicor9/efficientnet-b0-ffpp-c23`)

## Dataset

The local models use:

```text
saakshigupta/deepfake-detection-dataset-v3
```

Dataset page:

```text
https://huggingface.co/datasets/saakshigupta/deepfake-detection-dataset-v3
```

The dataset is stored as parquet files and contains human face images with binary labels:

```text
0 = fake
1 = real
```

In the current training run, the project used:

```text
Train: 205 images
Validation: 51 images
Test: 53 images
```

The test split had:

```text
Fake: 41 images
Real: 12 images
```

This is a small educational dataset, so the local model results should be treated as a project demo rather than a real forensic detector.

## Pipeline

The project pipeline is:

1. Download the Hugging Face parquet dataset.
2. Read images and labels with `pandas` and `pyarrow`.
3. Decode image bytes into PIL RGB images.
4. Resize images to `128 x 128`.
5. Apply training augmentation:
   - random horizontal flip
   - light brightness/contrast/saturation jitter
6. Convert images to tensors.
7. Normalize using ImageNet mean and standard deviation.
8. Train three Custom CNN variants with different stride/padding settings.
9. Train a ResNet18 transfer-learning baseline on the same split.
10. Evaluate all local models on the same test set.
11. Save metrics, graphs, and checkpoints.
12. Load the local models and pretrained Hugging Face model into Gradio.
13. Let the user upload a human face image and compare model predictions.

## Custom CNN Architecture

The Custom CNN is defined in `models.py`.

It is a compact convolutional classifier:

```text
Input: RGB image, 3 x 128 x 128

Conv Block 1:
  Conv2d(3 -> 24, kernel_size=3, stride=variable, padding=variable)
  BatchNorm2d(24)
  ReLU
  MaxPool2d(2)

Conv Block 2:
  Conv2d(24 -> 48, kernel_size=3, stride=1, padding=variable)
  BatchNorm2d(48)
  ReLU
  MaxPool2d(2)

Conv Block 3:
  Conv2d(48 -> 96, kernel_size=3, stride=1, padding=variable)
  BatchNorm2d(96)
  ReLU
  AdaptiveAvgPool2d(4 x 4)

Classifier:
  Flatten
  Dropout(0.35)
  Linear(96 * 4 * 4 -> 128)
  ReLU
  Dropout(0.35)
  Linear(128 -> 2)

Output:
  2 logits: fake / real
```

Three CNN hyperparameter variants are trained:

```text
CNN s1 p1: stride=1, padding=1, learning_rate=0.001
CNN s2 p1: stride=2, padding=1, learning_rate=0.001
CNN s1 p0: stride=1, padding=0, learning_rate=0.0008
```

The goal of varying stride and padding is to show how convolution geometry changes feature extraction:

- Higher stride reduces spatial resolution earlier and trains faster, but may lose small artifact details.
- Padding preserves edge information and keeps feature maps larger.
- No padding shrinks feature maps and can make the network focus more on central regions.

## ResNet18 Architecture

The ResNet18 model is also defined in `models.py`.

It uses torchvision's pretrained ResNet18:

```text
Backbone:
  ResNet18 pretrained on ImageNet

Training setup:
  Backbone frozen
  Only final classifier trained

Classifier replacement:
  Original fc layer removed
  Dropout(0.25)
  Linear(512 -> 2)

Output:
  2 logits: fake / real
```

This is transfer learning. Instead of learning all image features from the small deepfake dataset, ResNet18 reuses visual features learned from ImageNet and only trains a small final layer for fake/real classification.

Compared with the Custom CNN:

- ResNet18 has stronger pretrained visual features.
- It usually needs less project-specific data to start performing reasonably.
- Since the backbone is frozen, training is faster and less likely to overfit than fully fine-tuning the whole network.
- It may still miss deepfake-specific artifacts because ImageNet pretraining was not designed for fake-face forensics.

## Hugging Face ViT Deepfake Analyzer

The pretrained model used is:

```text
shunda012/vit-deepfake-detector
```

Model page:

```text
https://huggingface.co/shunda012/vit-deepfake-detector
```

This model is a Vision Transformer image classifier. It is more advanced than the local CNN because it processes an image as a sequence of visual patches instead of only using local convolution filters.

Reported model details:

```text
Architecture: ViT image classifier with LoRA fine-tuning
Training images: 12,000
Train split: 8,400
Validation split: 2,401
Test split: 1,199
Reported test accuracy: 85.32%
Reported test F1: 85.31%
Labels:
  0 = fake
  1 = real
```

### Hugging Face ViT Pipeline

The Hugging Face model pipeline is implemented in `hf_analyzer.py`.

The process is:

1. Create a local cache folder:

```text
models/huggingface/
```

2. Download the model and image processor from Hugging Face.

3. Load:

```python
ViTImageProcessor
ViTForImageClassification
```

4. Convert the uploaded image to RGB.

5. Use the Hugging Face image processor to prepare the image:

```text
resize / crop according to model config
convert to tensor
normalize using the model's expected statistics
create batched model input
```

6. Run the ViT model in inference mode:

```python
with torch.no_grad():
    logits = model(**inputs).logits
```

7. Convert logits into probabilities:

```python
softmax(logits)
```

8. Map model labels into:

```text
fake
real
```

9. Return confidence scores to Gradio.

### Why The Hugging Face Model Matters

The pretrained Hugging Face model was trained on much more data than the local demo models.

Our local run used only:

```text
205 training images
51 validation images
53 test images
```

The Hugging Face model reports:

```text
8,400 training images
2,401 validation images
1,199 test images
```

That difference matters because deepfake detection depends heavily on variety:

- different identities
- lighting conditions
- face poses
- compression levels
- skin textures
- camera quality
- generator artifacts
- editing artifacts around eyes, mouth, hair, and face boundaries

More diverse training data usually improves generalization. However, even the Hugging Face model is not perfect. In testing, it correctly classified a known real sample but misclassified one known fake sample as real. So it should still be used as a screening model, not as final proof.

## Pretrained EfficientNet-B0 CNN Analyzer

To avoid downloading a huge dataset and training from scratch, the project also uses:

```text
Xicor9/efficientnet-b0-ffpp-c23
```

Model page:

```text
https://huggingface.co/Xicor9/efficientnet-b0-ffpp-c23
```

This is a CNN-based deepfake detector, not a transformer. It uses EfficientNet-B0, an efficient convolutional architecture pretrained on ImageNet and fine-tuned for deepfake frame detection.

Reported model details:

```text
Architecture: EfficientNet-B0 CNN
Dataset: FaceForensics++ C23
Manipulation types: DeepFake, FaceSwap, Face2Face, NeuralTextures
Epochs: 8
Reported frame AUC: 0.933
Reported frame accuracy: 0.852
Reported frame F1: 0.843
Reported video accuracy: 0.88+
Input size: 224 x 224 RGB
Output labels:
  0 = real
  1 = fake
```

### EfficientNet-B0 CNN Architecture

The pretrained EfficientNet model is loaded in `efficientnet_analyzer.py` using torchvision's standard `efficientnet_b0` architecture.

Architecture summary:

```text
Input:
  RGB image resized to 224 x 224
  Convert to tensor

Backbone:
  EfficientNet-B0 convolutional feature extractor
  Mobile inverted bottleneck convolution blocks
  Squeeze-and-excitation channel attention
  Progressive downsampling through feature stages

Classifier:
  Original ImageNet classifier replaced
  Linear(in_features -> 2)

Output:
  real / fake logits
```

### EfficientNet-B0 CNN Inference Pipeline

The pretrained EfficientNet pipeline is implemented in `efficientnet_analyzer.py`.

The process is:

1. Download/cache the checkpoint:

```text
models/efficientnet_ffpp/efficientnet_b0_ffpp_c23.pth
```

2. Rebuild the EfficientNet-B0 architecture using torchvision.

3. Load the pretrained weights strictly into the architecture.

4. Convert uploaded image to RGB.

5. Resize to `224 x 224`.

6. Convert to tensor.

7. Run PyTorch inference with `torch.no_grad()`.

8. Apply softmax to get real/fake probabilities.

This model is useful here because it was trained on FaceForensics++ frame data, so it is closer to human deepfake manipulation than a generic AI-image detector. It also keeps the architecture CNN-based as requested.

## Training

Use Python 3.8 from the system. Do not create a virtual environment.

Install only the required parquet dependency:

```powershell
python -m pip install pyarrow
```

For the Hugging Face analyzer:

```powershell
python -m pip install "transformers==4.46.3" "safetensors==0.4.5"
```

Fast smoke run:

```powershell
python train.py --epochs 1 --max-samples 160 --batch-size 16
```

Better modest run:

```powershell
python train.py --epochs 5 --max-samples 520 --batch-size 16
```

Quick wrapper:

```powershell
python run_epochs.py 5
```

Change `5` to any epoch count.

## Better Dataset Training

The original parquet dataset is very small. For a stronger run, this project also supports:

```text
pujanpaudel/deepfake_face_classification
```

Dataset page:

```text
https://huggingface.co/datasets/pujanpaudel/deepfake_face_classification
```

This dataset reports:

```text
Total: 32,134 images
Fake: 16,060
Real: 16,060
Train: 25,696 images
Validation: 3,212 images
Test: 3,212 images
File size: about 5.42 GB
```

The full training split is stored as `train.rar`, so this project uses a practical light mode:

```text
val.zip -> used as train/validation source
test.zip -> used as test source
```

That gives a much better balanced imagefolder dataset without needing RAR extraction tools.

Download and prepare the better light dataset:

```powershell
python download_better_dataset.py --mode light
```

Train on it:

```powershell
python train.py --dataset df40-light --epochs 5 --max-samples 3000 --batch-size 16
```

Or with the quick wrapper:

```powershell
python run_epochs.py 5 --dataset df40-light --max-samples 3000
```

Use all available light training images by setting:

```powershell
python train.py --dataset df40-light --epochs 5 --max-samples 0 --batch-size 16
```

This better dataset should be more reliable than the small parquet run because it is balanced and has thousands of fake/real samples instead of a few hundred.

## What `max-samples` Means

`max-samples` controls how many images are selected from the training source before the train/validation split.

Example:

```powershell
python train.py --epochs 5 --max-samples 320
```

This selects a balanced subset from the training parquet file, then splits it into train and validation.

Important:

```text
max-samples does not limit the test set.
```

The test set is loaded separately.

## Outputs

Training saves files under `outputs/`:

```text
metrics.csv
model_registry.csv
model_registry.json
accuracy_comparison.png
loss_curves.png
confusion_matrices.png
best_model.pt
custom_cnn.pt
resnet18.pt
results.json
```

The app uses:

```text
outputs/custom_cnn.pt
outputs/resnet18.pt
models/huggingface/
models/efficientnet_ffpp/
```

The model registry files summarize all app models:

```text
Custom CNN
ResNet18
Hugging Face ViT
Pretrained EfficientNet-B0 CNN
```

Refresh them with:

```powershell
python export_model_registry.py
```

## Debugging Predictions

To check the models on known fake/real samples:

```powershell
python debug_predictions.py
```

The script prints predictions for:

```text
known fake sample
known real sample
```

It also creates example images with:

```powershell
python make_examples.py
```

Saved examples:

```text
examples/known_fake.png
examples/known_real.png
```

## Viewing Parquet Images

The dataset images are stored inside parquet files, so you cannot browse them directly like a normal image folder. Use this helper to export samples as PNG files:

```powershell
python export_dataset_images.py --split train --count-per-class 10
```

This saves images here:

```text
dataset_preview/train/fake/
dataset_preview/train/real/
```

Export both train and test samples:

```powershell
python export_dataset_images.py --split both --count-per-class 10
```

## Launch App

Run:

```powershell
python app.py
```

Open the local Gradio URL printed in the terminal, usually:

```text
http://127.0.0.1:7860
```

If that port is busy, Gradio may use:

```text
http://127.0.0.1:7861
```

## Notes

This is a compact educational detector, not a forensic guarantee. Real-world deepfake detection needs broader datasets, manipulation-specific validation, probability calibration, adversarial testing, and human review for high-stakes use.
=======
# CNN_BASED_FACE_DETECTOR
Tried to use cnn to tell apart ai generated and real faces
>>>>>>> 885fdabfcc33c2aa8c2bf06789c43f0bca789b13
