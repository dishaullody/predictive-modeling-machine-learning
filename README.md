# Predictive Modeling Using Machine Learning

## 📌 Project Overview

This project demonstrates a supervised machine learning workflow for predicting whether a breast tumor is **malignant or benign** using the Breast Cancer Wisconsin dataset.

Two classification algorithms were implemented and compared:

* Decision Tree Classifier
* Random Forest Classifier

The models were trained and tested using a train-test split, and their performance was evaluated using accuracy, classification reports, a confusion matrix, and an ROC curve.

## 🎯 Objectives

* Build a supervised machine learning model.
* Explore and prepare the dataset.
* Split the data into training and testing sets.
* Train a Decision Tree classification model.
* Train a Random Forest classification model.
* Compare the performance of both models.
* Evaluate the models using accuracy and classification metrics.
* Visualize model performance using a confusion matrix and ROC curve.

## 📊 Dataset

The project uses the **Breast Cancer Wisconsin dataset**, available through `scikit-learn`.

The dataset contains:

* **569 samples**
* **30 numerical features**
* **1 target variable**
* Two target classes: `0` and `1`

The features describe characteristics of cell nuclei obtained from digitized images of breast tissue.

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

## 🔄 Machine Learning Workflow

```text
Dataset
   ↓
Data Exploration
   ↓
Feature & Target Separation
   ↓
Train-Test Split
   ↓
Decision Tree
   ↓
Random Forest
   ↓
Predictions
   ↓
Model Evaluation
   ↓
Confusion Matrix & ROC Curve
   ↓
Model Comparison
```

## 🤖 Models Used

### 1. Decision Tree

A Decision Tree Classifier was trained using the training dataset and evaluated on the test dataset.

**Accuracy: 91.23%**

### 2. Random Forest

A Random Forest Classifier with 100 decision trees was trained and evaluated.

**Accuracy: 95.61%**

**ROC-AUC: 0.9937**

## 📈 Results

| Model         |   Accuracy |
| ------------- | ---------: |
| Decision Tree |     91.23% |
| Random Forest | **95.61%** |

The Random Forest model performed better than the Decision Tree based on test accuracy.

## 📊 Visualizations

### Confusion Matrix

The confusion matrix shows the correct and incorrect predictions made by the Random Forest model.

![Random Forest Confusion Matrix](Random%20Forest-Confusion%20Matrix.png)

### ROC Curve

The ROC curve demonstrates the classification performance of the Random Forest model across different classification thresholds.

The model achieved an **ROC-AUC score of 0.9937**.

![Random Forest ROC Curve](Random%20Forest-ROC%20Curve.png)

## 📁 Project Structure

```text
Predictive_Modeling_ML/
│
├── predictive_model.py
├── Random Forest-Confusion Matrix.png
├── Random Forest-ROC Curve.png
└── README.md
```

## ▶️ How to Run

### 1. Install the required libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 2. Run the Python file

```bash
python predictive_model.py
```

The program will train both models, display their evaluation results, and generate the confusion matrix and ROC curve.

## ✅ Conclusion

This project demonstrates the complete workflow of a supervised machine learning classification problem, including data exploration, feature preparation, model training, prediction, evaluation, and visualization.

Among the two models tested, **Random Forest achieved the best performance with an accuracy of 95.61% and an ROC-AUC score of 0.9937**.

## 👩‍💻 Author

**Disha**
