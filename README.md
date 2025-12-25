# Orchid52-Image-Classification-with-ConvNeXt-Large

![ORCHID](images/orchid.jpg)

This project implements a high-performance image classification pipeline for the Orchid52 dataset (52 classes of orchids). By leveraging Transfer Learning with a ConvNeXt-Large backbone and advanced data augmentation techniques (MixUp & CutMix), the model achieved a Final Score of 98.72% (Macro F1: 98.79%) on the external test set.

| Metric | Score |
| :--- | :--- |
| **Accuracy** | 98.65% |
| **Macro F1 Score** | 98.79% |
| **Final Score** | 98.72% |
| **Backbone** | ConvNeXt-Large |

> **Note:** The Final Score is calculated as `0.5 * Macro_F1 + 0.5 * Accuracy`.

## ✨ Features & Methodology
### 1. Advanced Data Augmentation
To improve generalization and robustness, the pipeline includes:
* **Standard Augmentation:** RandomFlip, RandomRotation, RandomZoom, RandomContrast, and RandomTranslation.
* **MixUp & CutMix:** Implemented custom logic to mix images and labels during training (`USE_MIXUP=True`, `USE_CUTMIX=True`), forcing the model to learn more robust features.

### 2. Two-Stage Training Strategy
* **Stage 1 (Cold Start):** The backbone is frozen, training only the top classification head for 10 epochs to stabilize weights.
* **Stage 2 (Fine-Tuning):** The entire model (or top N%) is unfrozen and fine-tuned for 50 epochs with a lower learning rate (10x smaller) to adapt to domain-specific features.

### 3. Performance Optimization
* **Mixed Precision Training:** Uses `mixed_float16` to accelerate training and reduce GPU memory usage.
* **tf.data Pipeline:** Utilizes `AUTOTUNE`, prefetch, and parallel mapping for efficient I/O.
* **Stratified Splitting:** Ensures class balance across Train/Validation sets.

### 4. Robust Evaluation Pipeline
The system automatically detects the dataset structure:
* **External Testing:** If an external test set (e.g., `test-en`) is detected, the model uses it for the final unbiased evaluation.
* **Internal Splitting:** If no external set is found, it automatically falls back to a stratified train/val/test split (8:1:1) to ensure rigorous evaluation.

## 📊 Training Visualization 
The training process shows stable convergence with no significant overfitting, thanks to the aggressive augmentation strategies.
> **Note:** The validation curves below are calculated using the **external test set** to ensure unbiased evaluation.
![Loss Curve](images/loss.png)
![Accuracy Curve](images/accuracy.png)
## 📝 Acknowledgments
* **Model Backbone:** ConvNeXt-Large (Weights pre-trained on ImageNet).
* **Dataset:** Orchid52 Dataset.