# Traffic Sign Recognition

Classifying 43 types of German traffic signs from real road images, comparing classical machine learning (HOG features) with convolutional neural networks.

## Dataset

The German Traffic Sign Recognition Benchmark (GTSRB):

- **39,209 training images** and **12,630 labelled test images**, in **43 classes**.
- Real photos taken from a moving car. Most are small (median 43 × 43 px), about 21% are very dark, and the classes are imbalanced (210 to 2,250 images per class).

The dataset is also available on [Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign). Extract it into a `data/` folder next to the notebook, so that `data/Train.csv`, `data/Test.csv`, `data/Meta.csv`, `data/train/`, `data/test/` and `data/meta/` exist.

## Approach

1. **EDA:** class distribution, sign categories, image sizes, brightness, and sample images from every class.
2. **Image preprocessing:**
   - Crop each image to the sign's bounding box, resize to 32 × 32 RGB, and normalise.
   - **Split validation by track.** Each sign was photographed about 30 times as the car approached it, so a random split would leak near-duplicate frames into validation.
   - **Data augmentation:** rotation, shift, zoom, brightness and contrast. There are **no horizontal flips**, because flipping turns "Keep left" into "Keep right".
3. **Models:**
   - HOG features with Linear SVM and with Random Forest.
   - A custom CNN with three convolution blocks, batch normalisation and dropout, trained with and without augmentation.
   - Early stopping and learning-rate reduction during training.
4. **Evaluation:** accuracy, macro precision, recall and F1, per-class F1, a confusion matrix and misclassified examples, all on the official test set.
5. **Prediction:** a `predict_sign(image_path)` function using the saved best model.

## Results (official test set, 12,630 images)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| **CNN + Augmentation** | **99.03%** | **0.986** | **0.987** | **0.986** |
| CNN | 98.15% | 0.968 | 0.969 | 0.967 |
| HOG + Random Forest | 94.22% | 0.957 | 0.902 | 0.925 |
| HOG + Linear SVM | 93.65% | 0.929 | 0.910 | 0.917 |

- The augmented CNN misclassifies only 123 of 12,630 test images.
- Most of its mistakes are between signs that look alike at low resolution:
  - 60 vs 80 km/h,
  - "Bumpy road" vs "Road work",
  - "Keep right" vs "Roundabout mandatory".
- **Limitation:** the model classifies images that already contain a single sign. A complete driver-assistance system would also need a detector (for example YOLO) to locate signs in a full camera frame.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook traffic_sign_recognition.ipynb
```

The full notebook takes about 30 minutes on a laptop CPU.
