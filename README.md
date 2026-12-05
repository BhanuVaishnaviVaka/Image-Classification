# Fashion Image Classification with CNN

End-to-end Fashion-MNIST image classification project comparing an **MLP baseline** with a **Convolutional Neural Network (CNN)**. Built with Python, TensorFlow/Keras, scikit-learn, and Matplotlib.

## Google Colab
Open [Fashion_Image_Classification_CNN.ipynb](Fashion_Image_Classification_CNN.ipynb) in Google Colab. Select GPU in **Runtime → Change runtime type** if available; CPU also works. Run cells in order.

## Local usage
```bash
pip install -r requirements.txt
python train.py
```

## Dataset
Fashion-MNIST, built into Keras: 60,000 official training images and 10,000 test images. Images are 28×28 grayscale in ten clothing categories. Stratified validation split of 10,000 images from the official training partition produces:
- Training: 50,000
- Validation: 10,000
- Test: 10,000 (held out through training)

## Methodology
1. Load and inspect Fashion-MNIST.
2. Normalize pixel intensities from 0–255 to 0–1 and add a grayscale channel dimension.
3. Make a reproducible stratified validation split.
4. Train MLP baseline (Flatten → Dense 128 → Softmax).
5. Train CNN (Conv 32 → BatchNorm → Pool → Conv 64 → BatchNorm → Pool → Dense 128 → Dropout → Softmax).
6. Monitor validation loss using early stopping; evaluate both models using the untouched test set.
7. Export test accuracy/loss, confusion matrix, class-wise precision/recall/F1, sample prediction images and confidence scores.
8. Save Keras models and inspect prediction examples directly in the notebook.

## Generated results (after training)
- `models/fashion_cnn.keras`
- `models/baseline_mlp.keras`
- `models/class_names.json`
- `results/accuracy_curve.png`, `results/loss_curve.png`
- `results/confusion_matrix.png`
- `results/model_comparison.png`, `results/model_comparison.csv`
- `results/classification_report.csv`
- `results/sample_predictions.png`, `results/prediction_logs.csv`
- `results/metrics.json`

## Verified Google Colab results (5 December 2026)

These are real results from the user-provided Fashion-MNIST training run, evaluated on the official held-out **10,000 test images**:

| Metric | MLP baseline | CNN |
|---|---:|---:|
| Test accuracy | 85.39% | **89.95%** |
| Test loss | 0.4019 | **0.2678** |

- CNN improvement over the MLP: **4.56 percentage points**
- CNN macro F1-score: **89.96%**
- CNN training epochs: **7** (early stopping)
- Lowest recall category: **Shirt (72.6%)**; highest: **Sneaker (98.7%)**

The verified `results/metrics.json`, `results/model_comparison.csv`, and `results/classification_report.csv` are included in this repository. Generated plots, full prediction logs, and large model weights are retained in the original Colab results archive and are not currently committed here.

## Limitations
The model works best with black-background, low-resolution, grayscale fashion images matching Fashion-MNIST. Normal color photographs may be out of distribution. Softmax scores should not be interpreted as guaranteed correctness.

## Future work
Data augmentation, hyperparameter tuning, class confusion analysis, calibration, and evaluation on real-world fashion photographs.
