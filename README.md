# Breast Cancer Classification using Tree Ensemble Models

Comparing Random Forest and Gradient Boosting on breast cancer classification, with decision boundaries projected into 2D via PCA.

![Decision Boundary]![alt text](image.png)

---

## What this project is

I built Random Forest and Gradient Boosting from scratch in NumPy as part of learning ensemble methods from first principles. This project applies both models to a real clinical dataset and visualizes how they partition the feature space — making the difference between bagging and boosting concrete rather than theoretical.

The dataset is the [Breast Cancer Wisconsin dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) — 569 patient tumor samples, each described by 30 nuclear morphology features extracted from fine needle aspirate (FNA) microscopy images. The task is binary: malignant vs benign.

---

## The visualization trick

Breast cancer has 30 features, impossible to plot directly. The approach here:

1. Train both models on all 30 features (full signal)
2. Reduce the data to 2D with PCA (for visualization only)
3. Build a meshgrid in PCA space, inverse-transform each point back to 30D, get predictions
4. Plot those predictions as a colored background in 2D

This means the boundaries reflect what the actual 30-feature models learned — not a weaker 2D approximation.

---

## Results

| Model | Test Accuracy |
|---|---|
| Random Forest (scratch) | 96.49% |
| Gradient Boosting (scratch) | 95.61% |

Both models perform strongly, which makes sense as the breast cancer dataset is relatively clean and well-separated. Even logistic regression gets ~97% here, so raw accuracy isn't the interesting part.

---

## What the boundaries actually show

The more interesting result is *where* the two models diverge.

**Random Forest** uses bagging — each tree votes independently on a bootstrap sample. Outliers get seen by ~63% of trees but get outvoted by the majority. The boundary is smooth and conservative around edge cases.

**Gradient Boosting** uses sequential residual fitting where each round focuses harder on the samples the previous round got wrong. That borderline malignant sample that RF smoothed over? GBM chases it. The boundary adjusts specifically around difficult examples.

In the visualization, you can see GBM producing a tighter, more deliberate boundary around the outlier cluster near the decision edge, exactly what you'd expect from a model that's designed to prioritize hard examples over easy ones.

This also explains the slight accuracy difference: RF's smoothing is a feature on noisy real-world data, not a bug. On a cleaner dataset like this one, GBM's aggression doesn't always translate to higher test accuracy.

---

## Why these features matter biologically

The top predictive features in this dataset — `worst concave points`, `worst radius`, `mean concave points` — correspond to nuclear irregularity and tumor size, which are well-established markers in cancer pathology. Malignant cells tend to have larger, more irregular nuclei with pronounced concavities, which is visible under microscopy in FNA samples. The models are essentially learning the same morphological signals a pathologist looks for, from quantified measurements of the same images.

---

## Stack

Python · NumPy · scikit-learn (PCA, StandardScaler, dataset) · Matplotlib

---

## Possible Additions

- SHAP TreeExplainer on top of these models to explain individual predictions
- OOB error curve for the RF implementation
- Same visualization on a noisier dataset (PIMA Diabetes) where the boundary differences are more dramatic