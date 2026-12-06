# PlantVillage Tomato Disease Classification

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1tkuJ2BBzHthyCEq4rQ_wqXFnEdq88leE?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-orange)

**Student project** for the Deep Learning course at **Istanbul Arel University**.

The project uses leaf photos to find **tomato diseases**. The model looks at one leaf and predicts one of **10 classes**.

**Public Colab notebook (with all results):** [Open the notebook](https://colab.research.google.com/drive/1tkuJ2BBzHthyCEq4rQ_wqXFnEdq88leE?usp=sharing)

---

## Table of contents

1. [Project goal](#project-goal)
2. [Dataset](#dataset)
3. [What is inside the notebook](#what-is-inside-the-notebook)
4. [Results](#results)
5. [How to run](#how-to-run)
6. [Project files](#project-files)
7. [Useful links](#useful-links)
8. [Authors](#authors)

---

## Project goal

The goals are:

- Download and look at the **PlantVillage** images.
- Train a **CNN** (Convolutional Neural Network) from scratch.
- Use the CNN as a **feature extractor**.
- Compare **classical machine learning** and **ensemble** models.
- Try **K-Means** clustering (unsupervised learning).
- Explain one prediction with **Grad-CAM** (XAI).

> [!WARNING]
> **Note:** The **test set** is kept separate. It is used only for the final evaluation.

---

## Dataset

| Item | Value |
|---|---|
| **Name** | PlantVillage |
| **Source** | [Hugging Face](https://huggingface.co/datasets/mohanty/PlantVillage) |
| **Plant used** | Tomato only |
| **Classes** | 10 |
| **Images** | 18,160 |
| **Image folder** | `PlantVillage/raw/color` |

### The 10 classes

1. Bacterial spot
2. Early blight
3. Late blight
4. Leaf mold
5. Septoria leaf spot
6. Spider mites (two-spotted spider mite)
7. Target spot
8. Tomato yellow leaf curl virus
9. Tomato mosaic virus
10. Healthy

### Data split

| Set | Images | Share |
|---|---|---|
| **Training** | 12,712 | 70% |
| **Validation** | 2,724 | 15% |
| **Test** | 2,724 | 15% |

The split is a **stratified split**. Each set keeps the same class proportions.

> [!WARNING]
> **Note:** The classes are **not balanced**. The yellow leaf curl virus class has 5,357 images. The mosaic virus class has only 373 images. This is why **macro-F1** is shown next to accuracy.

---

## What is inside the notebook

| Step | Topic |
|---|---|
| 1 | Install and import libraries (fixed random seed) |
| 2 | Find the 10 tomato classes |
| 3 | Build the image list, count the images and show one example per class |
| 4 | Train, validation and test split |
| 5 | Preprocessing (resize to 160 x 160, images kept on the GPU, normalize, augmentation) |
| 6 | Build the **CNN** |
| 7 | Train the CNN and watch **overfitting** |
| 8 | Evaluate the CNN on the test set |
| 9 | Extract **128 CNN features** (embeddings) |
| 10 | **Supervised models**: Logistic Regression, Linear SVM, Random Forest |
| 11 | **Boosting** (AdaBoost) and **Stacking** |
| 12 | **K-Means** clustering with PCA |
| 13 | **Decision boundaries** (2D illustration) |
| 14 | Final comparison on the test set |
| 15 | **Grad-CAM** (Explainable AI) |
| 16 | Test a new leaf image |
| 17 | Save the model and the results |
| 18 | Conclusion |

### CNN settings

| Setting | Value |
|---|---|
| Image size | 160 x 160 |
| Batch size | 32 |
| Optimizer | Adam (learning rate 0.001, weight decay 1e-4) |
| Loss | Cross-Entropy |
| Epochs | 5 |
| Dropout | 0.3 |
| Precision | Mixed precision (float16) on GPU |
| Model selection | Best **validation loss** |
| Parameters | 242,826 |
| Training time | About 0.9 minutes on a T4 GPU (10 to 12 seconds per epoch) |
| Pre-trained model | **No**. The CNN is trained from scratch. |

### Repeatable results

All random steps use the seed **42**. File lists are sorted and the GPU is set to repeatable mode. The same Colab runtime (T4 GPU) gives the same results at each run.

> [!WARNING]
> **Note:** Small differences are possible on other hardware (for example, another GPU) or with other library versions.

---

## Results

> [!TIP]
> **In short:** The small CNN reaches **93.25%** test accuracy. Classical models on the CNN features reach about **97.6%**. **Stacking** is the best model with **97.69%**.

### Final comparison on the test set

| Model | Test accuracy | Test macro-F1 |
|---|---|---|
| **Stacking** | **0.9769** | **0.9719** |
| **Linear SVM** (on CNN features) | 0.9758 | 0.9704 |
| **AdaBoost** (Boosting) | 0.9343 | 0.9187 |
| **CNN** | 0.9325 | 0.9146 |

Linear SVM is the best classical model on the validation set. It was chosen for the test.

### Validation results

| Model | Validation accuracy | Validation macro-F1 |
|---|---|---|
| Stacking | 0.9754 | 0.9716 |
| Linear SVM | 0.9743 | 0.9693 |
| Logistic Regression | 0.9732 | 0.9690 |
| Random Forest (Bagging) | 0.9725 | 0.9674 |
| AdaBoost (Boosting) | 0.9372 | 0.9242 |

### CNN training

| Epoch | Train loss | Train acc. | Val. loss | Val. acc. |
|---|---|---|---|---|
| 1 | 0.8619 | 0.7318 | 0.6033 | 0.8021 |
| 2 | 0.5313 | 0.8251 | 0.3302 | 0.9060 |
| 3 | 0.4247 | 0.8608 | 0.2719 | 0.9170 |
| 4 | 0.3479 | 0.8870 | 0.2258 | 0.9277 |
| 5 | **0.3058** | **0.8987** | **0.2048** | **0.9343** |

### K-Means clustering

| Score | Value |
|---|---|
| **Adjusted Rand Index (ARI)** | 0.5028 |
| **Normalized Mutual Information (NMI)** | 0.6505 |

The labels are **not** given to K-Means. They are used only to check the clusters.

### Grad-CAM example

- True class: **Target spot**
- Predicted class: **Target spot**
- Confidence: **0.9896**

> [!WARNING]
> **Note:** Grad-CAM shows where the model looked. It does **not** prove that the model understands the disease like a plant expert.

### Main findings

- The **CNN** reaches **93.25%** test accuracy and a macro-F1 of **0.9146**.
- Classical models on **CNN features** do better than the CNN alone.
- **Stacking** is the best model. It is only 3 test images better than Linear SVM, so the two are almost equal.
- **Early blight** has the lowest recall for the CNN (0.58). It is often predicted as Late blight.
- The **yellow leaf curl virus** class and the **healthy** class have the best F1-score (0.97).
- Both losses go down at each epoch. The best epoch (lowest **validation loss**) is epoch 5.
- The photos are taken in the lab on a plain background. The results do not prove the same accuracy in real fields.

---

## How to run

### Option 1: Google Colab (easiest)

> [!NOTE]
> **Action:**
> 1. Click the **Open in Colab** button at the top of this page.
> 2. Go to **Runtime**, then **Change runtime type**.
> 3. Choose **T4 GPU**.
> 4. Click **Runtime**, then **Run all**.

The first code cell downloads the dataset (about **2 GB**) from Hugging Face. This takes a short time on Colab. The training takes about **1 minute** on a T4 GPU.

### Option 2: Your own computer

> [!NOTE]
> **Action:**
> 1. Download the notebook from this repository.
> 2. Open it in **Jupyter** or **VS Code**.
> 3. Run the cells in order.

You need **Python 3** and these libraries:

```text
datasets
huggingface_hub
torch
torchvision
scikit-learn
matplotlib
seaborn
pandas
tqdm
pillow
```

> [!WARNING]
> **Note:** A **GPU** is not required, but training is much faster with one. The notebook is made for a GPU.

### Test your own leaf image

In step 16, remove the `#` at the start of the example line. Then change the path to the path of your image and run the cell.

---

## Project files

| File | Description |
|---|---|
| `PlantVillage_Tomato_Disease_Classification.ipynb` | Main notebook with all the code |
| `README.md` | This file |
| `AhmedBahgat_Project_Paper.pdf` | Project paper (PDF) |
| `tomato_disease_cnn.pth` | Saved CNN model (created by the notebook) |
| `model_comparison_results.csv` | Final comparison table (created by the notebook) |
| `class_examples.png` | One example image for each class (created by the notebook) |

---

## Useful links

1. **Public Colab notebook:** [https://colab.research.google.com/drive/1tkuJ2BBzHthyCEq4rQ_wqXFnEdq88leE?usp=sharing](https://colab.research.google.com/drive/1tkuJ2BBzHthyCEq4rQ_wqXFnEdq88leE?usp=sharing)
2. **Dataset (Hugging Face):** [https://huggingface.co/datasets/mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage)
3. **Google Scholar (Mohanty et al., 2016 paper):** [Search the paper](https://scholar.google.com/scholar?q=%22Using+Deep+Learning+for+Image-Based+Plant+Disease+Detection%22)
4. **Original scientific paper (Frontiers):** [https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/full](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2016.01419/full)
5. **GitHub project:** [https://github.com/Mahamadou-M-Traore/PlantVillage-Tomato-Disease-Classification](https://github.com/Mahamadou-M-Traore/PlantVillage-Tomato-Disease-Classification)

---

## Authors

**Ahmed Mahmoud Bahgat Mohamed Abdelmoula**
Computer Engineering student, Istanbul Arel University

**Mahamadou Massaman Traore**
Computer Engineering student, Istanbul Arel University

GitHub: [Mahamadou-M-Traore](https://github.com/Mahamadou-M-Traore)

---

## Credits

The PlantVillage dataset comes from the work of **Mohanty, Hughes and Salathé (2016)**. Please read the original paper for more details.
