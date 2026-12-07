# MNIST Handwritten Digit Classification

## Project Overview

This project explores handwritten digit recognition using the **MNIST dataset**, a widely used benchmark dataset in machine learning and computer vision. The objective is to develop machine learning models capable of identifying handwritten digits (0–9) from image data.

The project follows a practical machine learning workflow, covering data exploration, preprocessing, model training, performance evaluation, and image denoising.

Particular attention is given to understanding classification performance beyond accuracy, using evaluation techniques such as cross-validation, confusion matrices, precision, recall, and precision-recall curves.

## Objectives

The major objectives of this project are to:

- Explore and understand the structure of the MNIST handwritten digit dataset.
- Develop machine learning models for handwritten digit classification.
- Implement binary classification to distinguish digit 5 from other digits.
- Apply Stochastic Gradient Descent (SGD) for classification.
- Evaluate model performance using appropriate classification metrics.
- Understand the relationship between precision, recall, and classification thresholds.
- Compare classification performance using different machine learning algorithms.
- Explore image denoising by training a model to reconstruct original images from noisy inputs.

## Dataset Description

The MNIST dataset consists of 70,000 grayscale images of handwritten digits, covering ten classes (0–9).

Each image contains 28 × 28 pixels, represented as a flattened array of 784 numerical features.

**Dataset characteristics:**

| Attribute | Description |
|---|---|
| Dataset | MNIST |
| Total images | 70,000 |
| Image dimensions | 28 × 28 pixels |
| Features per image | 784 |
| Number of classes | 10 (0–9) |
| Image format | Grayscale |
| Pixel intensity | 0–255 |

The dataset is divided into training and test sets to support model development and independent evaluation.

## Technologies and Libraries

The project was implemented using Python and the following libraries:

- **NumPy:** Numerical computations and manipulation of image arrays.
- **Pandas:** Data manipulation and analysis where applicable.
- **Matplotlib:** Data visualization and plotting.
- **Scikit-learn:** Machine learning algorithms, preprocessing, model evaluation, and cross-validation.
- **Jupyter Notebook:** Interactive development and documentation.

## Project Workflow and Implementation

### 1. Data Loading and Exploration

The MNIST dataset was loaded and examined to understand its structure, dimensions, and distribution.

Individual handwritten digit images were visualized to understand how pixel intensity values represent handwritten characters.

### 2. Data Preprocessing

The image data was prepared for machine learning by examining its feature representation and ensuring it was in a suitable format for model training.

Each 28 × 28 image was represented as a 784-dimensional feature vector.

### 3. Binary Classification: Detecting Digit 5

The first classification task focused on identifying whether an image represented the digit 5 or another digit.

The target labels were transformed into binary classes:

- **True:** The image represents digit 5.
- **False:** The image represents any other digit.

This provided an opportunity to investigate binary classification and understand how machine learning algorithms distinguish between two classes.

### 4. Stochastic Gradient Descent (SGD) Classifier

A Stochastic Gradient Descent (SGD) classifier was implemented for the binary classification task.

SGD is an optimization technique that updates model parameters using individual training examples or small batches of examples, making it suitable for large datasets.

The classifier was trained to distinguish digit 5 from all other digits.

### 5. Model Evaluation Using Cross-Validation

To obtain a more reliable assessment of model performance, cross-validation techniques were explored.

The implementation included:

- Stratified K-Fold Cross-Validation.
- `cross_val_score()` for evaluating model performance across multiple folds.
- `cross_val_predict()` for generating predictions on validation folds.

Stratified sampling helps maintain the proportion of classes across the different folds, which is particularly useful when dealing with imbalanced classification datasets.

### 6. Confusion Matrix

A confusion matrix was generated to examine the classification results in greater detail.

The matrix provides four important outcomes:

- **True Positives (TP):** Actual digit 5 images correctly classified as digit 5.
- **True Negatives (TN):** Non-5 images correctly classified as non-5.
- **False Positives (FP):** Non-5 images incorrectly classified as digit 5.
- **False Negatives (FN):** Actual digit 5 images incorrectly classified as non-5.

This helped identify the types of classification errors made by the model.

### 7. Precision and Recall Analysis

The project examined two important classification metrics:

**Precision:** Measures the proportion of positive predictions that are actually correct.

Precision = TP / (TP + FP)

**Recall:** Measures the proportion of actual positive cases correctly identified by the model.

Recall = TP / (TP + FN)

These metrics provide additional insight into model performance, particularly when accuracy alone does not adequately describe classification quality.

### 8. Precision-Recall Trade-off and Threshold Selection

The relationship between precision and recall was investigated by examining how changes in the classification threshold affect model predictions.

A precision-recall curve was generated to visualize this relationship.

The analysis demonstrated that increasing the classification threshold generally increases precision while reducing recall, whereas lowering the threshold generally increases recall at the expense of precision.

This highlights the importance of selecting an appropriate classification threshold based on the objectives of a machine learning application.

### 9. Random Forest Classifier

A Random Forest classifier was also explored as an alternative classification approach.

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees to improve predictive performance and generalization.

Its classification performance was examined using relevant evaluation metrics.

### 10. Image Denoising

The project also explored an image denoising task using the MNIST dataset.

Random noise was introduced into the pixel intensities of the training and test images using NumPy's random integer generation functionality.

The original, unmodified images were retained as the target outputs.

The objective was to train a machine learning model to reconstruct clean handwritten digit images from their noisy counterparts.

This exercise demonstrates an application of machine learning beyond conventional classification, introducing the concept of image restoration.

## Key Machine Learning Concepts Explored

Through this project, the following concepts were implemented and explored:

- Supervised Learning
- Binary Classification
- Multiclass Classification
- Stochastic Gradient Descent
- Ensemble Learning
- Random Forest
- Stratified K-Fold Cross-Validation
- Confusion Matrix
- Precision and Recall
- Precision-Recall Curves
- Classification Thresholds
- Model Evaluation
- Image Noise Generation
- Image Denoising

## Project Structure

```text
MNIST-Handwritten-Digit-Classification/
│
├── MNIST_Classification.ipynb
├── README.md
│
└── images/
    ├── confusion_matrix.png
    ├── precision_recall_curve.png
    └── digit_predictions.png
```

*Note: The images folder is optional and should contain only visualizations exported from the notebook.*

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/MNIST-Handwritten-Digit-Classification.git
```

2. Navigate to the project directory:

```bash
cd MNIST-Handwritten-Digit-Classification
```

3. Install the required libraries:

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

4. Launch Jupyter Notebook:

```bash
jupyter notebook
```

5. Open `MNIST_Classification.ipynb` and execute the cells sequentially.

## Key Learnings

This project provided practical exposure to the machine learning classification workflow and strengthened my understanding of how classification models are developed, evaluated, and improved.

Some of the major takeaways include:

- Understanding why accuracy alone may not be sufficient for evaluating classification models.
- Applying cross-validation to obtain more reliable performance estimates.
- Understanding the implications of false positives and false negatives.
- Exploring how classification thresholds influence precision and recall.
- Comparing different machine learning approaches.
- Understanding how machine learning can be applied to image restoration tasks.

## Future Improvements

Potential extensions to this project include:

- Exploring additional classification algorithms.
- Performing systematic hyperparameter optimization.
- Implementing multiclass classification across all ten digits.
- Exploring convolutional neural networks (CNNs) for handwritten digit recognition.
- Comparing different image denoising approaches.
- Evaluating models using additional performance metrics.

## Acknowledgements

This project was developed as part of my practical learning journey in Machine Learning, with reference to the book:

**Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow** by Aurélien Géron.

The project provided an opportunity to translate theoretical machine learning concepts into practical implementations using Python and Scikit-learn.

---

**Author:** Abubakre Omobowale Oseni

**Focus Areas:** Machine Learning | Data Science | Artificial Intelligence | Python
