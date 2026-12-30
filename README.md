# Transfer Learning for Pneumonia Classification

An undergraduate thesis project comparing four ImageNet-pretrained convolutional neural networks for binary classification of chest X-ray images as **normal** or **pneumonia**. The study investigates how transferred visual features can be adapted to a medical image classification task and compares the models using accuracy, confusion matrices, precision, recall, and F1-score.

> Academic research project; not clinically validated or intended for medical diagnosis.

## Results at a glance

| Model | Input size | Epochs | Final training accuracy | Final validation accuracy (624 images) | Held-out accuracy (16 images) |
|---|---:|---:|---:|---:|---:|
| DenseNet201 | 150 × 150 | 20 | 98.66% | **94.23%** | **93.75% (15/16)** |
| InceptionV3 | 224 × 224 | 15 | 98.87% | 94.07% | **93.75% (15/16)** |
| Xception | 150 × 150 | 15 | 98.85% | 92.79% | **93.75% (15/16)** |
| ResNet50 | 150 × 150 | 20 | 98.70% | 91.83% | 87.50% (14/16) |

These figures are taken from the final epoch logs and classification reports in the supplied notebooks, which differ slightly from the rounded accuracy values and Xception epoch count in the written thesis. DenseNet201 had the highest final training-validation accuracy. Three architectures correctly classified 15 of the 16 final evaluation images; ResNet50 classified 14 correctly. The small held-out set does not establish a reliable ranking between models.

The machine-readable results are available in [results.csv](results.csv).

## Dataset and experimental split

The study uses Kaggle's [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset, which is organized into folders for the two target classes.

| Dataset folder | Normal | Pneumonia | Total | Role in these experiments |
|---|---:|---:|---:|---|
| `train/` | 1,341 | 3,875 | 5,216 | Model training |
| `test/` | 234 | 390 | 624 | Validation during training |
| `val/` | 8 | 8 | 16 | Final held-out evaluation |
| Total | 1,583 | 4,273 | 5,856 | |

The folder names above follow the dataset's original organization. The notebook uses the dataset's `test/` folder for training-time validation and its much smaller `val/` folder for final evaluation. Raw dataset files and trained weights are not included; download the dataset separately under its applicable terms.

## Methodology

### 1. Preprocessing and augmentation

- Resized chest radiographs to 150 × 150 RGB inputs, except InceptionV3, which used 224 × 224.
- Rescaled pixel intensities by 1/255.
- Applied training-only augmentations: rotation, horizontal flip, width/height shifts, zoom and shear.
- Used a batch size of 32; validation and held-out images were rescaled without augmentation.

### 2. Transfer learning

Each experiment loads an ImageNet-pretrained backbone without its original classification head and adds a task-specific binary classifier:

```text
Chest X-ray (RGB)
    ↓
ImageNet-pretrained CNN backbone (include_top=False)
    ↓
Global average pooling
    ↓
Dropout (0.5)
    ↓
Batch normalization
    ↓
Dense (1, sigmoid)
    ↓
Normal / Pneumonia
```

The notebooks train with binary cross-entropy and the Adam optimizer at a learning rate of 0.0001. The backbone layers were not explicitly frozen, so the code fine-tunes the pretrained networks along with the new classification head.

### 3. Evaluation

Final predictions were thresholded at 0.5, then compared with the 16 held-out labels. Class 0 represents normal and class 1 represents pneumonia.

| Model | Normal precision | Normal recall | Normal F1 | Pneumonia precision | Pneumonia recall | Pneumonia F1 |
|---|---:|---:|---:|---:|---:|---:|
| DenseNet201 | 1.00 | 0.88 | 0.93 | 0.89 | 1.00 | 0.94 |
| InceptionV3 | 1.00 | 0.88 | 0.93 | 0.89 | 1.00 | 0.94 |
| Xception | 1.00 | 0.88 | 0.93 | 0.89 | 1.00 | 0.94 |
| ResNet50 | 1.00 | 0.75 | 0.86 | 0.80 | 1.00 | 0.89 |

The original notebooks also report ROC-AUC values of 0.9375 (DenseNet201, InceptionV3 and Xception) and 0.8750 (ResNet50). However, they compute ROC-AUC from **thresholded class predictions**, rather than continuous model scores. These should not be treated as standard probability-based ROC-AUC estimates.

## Visual results

### Training curves

| DenseNet201 | InceptionV3 |
|---|---|
| ![DenseNet201 training curves](figures/densenet201_training_curves.png) | ![InceptionV3 training curves](figures/inceptionv3_training_curves.png) |
| **Xception** | **ResNet50** |
| ![Xception training curves](figures/xception_training_curves.png) | ![ResNet50 training curves](figures/resnet50_training_curves.png) |

### Confusion matrices (16 held-out images)

| DenseNet201 | InceptionV3 |
|---|---|
| ![DenseNet201 confusion matrix](figures/densenet201_confusion_matrix.png) | ![InceptionV3 confusion matrix](figures/inceptionv3_confusion_matrix.png) |
| **Xception** | **ResNet50** |
| ![Xception confusion matrix](figures/xception_confusion_matrix.png) | ![ResNet50 confusion matrix](figures/resnet50_confusion_matrix.png) |

The original hard-label ROC curves are also provided for [DenseNet201](figures/densenet201_roc_curve.png), [InceptionV3](figures/inceptionv3_roc_curve.png), [Xception](figures/xception_roc_curve.png) and [ResNet50](figures/resnet50_roc_curve.png). All figures are extracted from the original notebook outputs.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── results.csv
├── Densenet201.ipynb
├── Resnet50.ipynb
├── Inception.ipynb
├── Xception2.ipynb
└── figures/
    └── 12 evaluation plots (training curves, confusion matrices, ROC curves)
```

## Run the experiments

1. Download and extract the Kaggle dataset into the local directory shown below:

   ```text
   data/chest_xray/
   ├── train/
   │   ├── NORMAL/
   │   └── PNEUMONIA/
   ├── test/
   │   ├── NORMAL/
   │   └── PNEUMONIA/
   └── val/
       ├── NORMAL/
       └── PNEUMONIA/
   ```

2. Install the dependencies in a compatible Python environment:

   ```bash
   pip install -r requirements.txt
   jupyter lab
   ```

3. Open one of the four notebooks and execute its cells from the repository root. A GPU-enabled environment is recommended for fine-tuning CNNs.

   Alternatively, run the notebooks in Google Colab and set the environment variable `CHEST_XRAY_DIR` to the dataset folder after mounting Google Drive, if needed. For instance:

   ```python
   from google.colab import drive
   import os
   drive.mount('/content/drive')
   os.environ['CHEST_XRAY_DIR'] = '/content/drive/MyDrive/archive/chest_xray'
   ```

   Run this configuration before the notebook's dataset-loading cell.

The experiments were originally performed in Google Colab with TensorFlow/Keras. Legacy notebook APIs may require compatible package versions; the original environment was not fully recorded. Saved outputs are provided for inspection without retraining. The notebook copies have portable dataset paths and a corrected InceptionV3 single-image helper size; the original training settings and experimental outputs have otherwise been preserved.

## Limitations and future work

- Final evaluation uses only 16 images, so one error changes accuracy by 6.25 percentage points. A larger, patient-independent test set and external validation are needed.
- The training set is imbalanced and this study does not report confidence intervals, repeated runs, or patient-level split verification.
- The experiments use common 1/255 rescaling rather than each backbone's specific expected input preprocessing; a controlled comparison could test architecture-specific preprocessing.
- The original ROC curves use predicted class labels. Future evaluations should calculate ROC-AUC using continuous probabilities and include precision-recall curves.
- Inputs and epoch counts differ across architectures, so training time and performance comparisons are not fully controlled.

## Author

Bilal Khan — undergraduate computer science thesis, BITS Pilani, Dubai Campus.

### References

- Kaggle: Chest X-Ray Images (Pneumonia), dataset linked above.
- He et al., *Deep Residual Learning for Image Recognition*, 2016.
- Huang et al., *Densely Connected Convolutional Networks*, 2017.
- Szegedy et al., *Rethinking the Inception Architecture for Computer Vision*, 2016.
- Chollet, *Xception: Deep Learning with Depthwise Separable Convolutions*, 2017.
