# 🛒 Online Shopper Purchase Intention Project

This project focuses on a classic e-commerce problem: predicting whether a user's browsing session will result in a purchase. The model analyzes various on-site behaviors and metrics to classify a session's outcome. The core challenge of this project was handling a highly imbalanced dataset, where non-purchase events vastly outnumber purchase events.

## 📊 Dataset

The project uses the "Online Shoppers Purchasing Intention Dataset" from the UCI Machine Learning Repository. This dataset captures the behavior of over 12,000 unique user sessions on an e-commerce website.  
**Data Source:** [Online Shoppers Purchasing Intention Dataset on Kaggle](https://www.kaggle.com/datasets/imakash3011/online-shoppers-purchasing-intention-dataset)  
**File Used:** online_shoppers_intention.csv

### Feature Descriptions

The dataset includes various features about each session, including:  
- **Page Metrics:** Administrative, Informational, ProductRelated pages visited and the duration spent on them.  
- **Engagement Metrics:** BounceRates, ExitRates, and PageValues (a metric calculated by Google Analytics that represents the average value of a page that a user visited before landing on the goal page or completing an e-commerce transaction).  
- **Session Info:** Month, VisitorType, and whether the session occurred on a Weekend.  
- **Revenue:** The target variable, indicating whether the session ended in a purchase (True/False).

## 🧹 Data Preprocessing

A comprehensive preprocessing pipeline was developed to prepare the data for modeling:  
- **Data Encoding:** Boolean features (Weekend, Revenue) were converted to integers (0 or 1). Categorical features (Month, VisitorType) were one-hot encoded using `pd.get_dummies`.  
- **Feature Scaling:** All numerical features were scaled using scikit-learn's StandardScaler to ensure equal treatment by logistic regression.

## 📈 Exploratory Data Analysis (EDA)

- **Purchase Intention Distribution:**  
 ![Revenue Distribution](images/01_revenue_distribution.png)

  - *Analysis:* The dataset is highly imbalanced. The vast majority of sessions do not result in a purchase, a typical pattern for e-commerce websites. This imbalance must be addressed during model training.  

- **Purchase Intention by Visitor Type:**  

 ![visitor_type_vs_revenue](images/02_visitor_type_vs_revenue.png)

  - *Analysis:* Returning visitors are the largest traffic segment and account for most purchases, highlighting their importance.  

- **Key Engagement Metrics vs. Purchase Intention:**  

 ![key_metrics_vs_revenue](images/03_key_metrics_vs_revenue.png)

  - *Analysis:* PageValues is the strongest predictor, with purchasing sessions showing higher values. Sessions leading to purchase have lower ExitRates and BounceRates, indicating higher engagement.

## 🤖 Model Training

A LogisticRegression model was trained to predict Revenue outcome, focusing on handling class imbalance.

- **Handling Imbalance:** Two methods compared:  
  - `class_weight='balanced'`: Logistic regression parameter adjusting weights inversely proportional to class frequencies.  
  - SMOTE (Synthetic Minority Over-sampling Technique): Generates synthetic data points for minority class.  
- **Model Selection:** The `class_weight='balanced'` model was chosen due to slightly better recall for buyers, prioritizing correct identification of purchasers.

### Model Performance (class_weight='balanced')

| Class       | Precision | Recall | F1-Score | Support |
|-------------|-----------|--------|----------|---------|
| No Purchase | 0.95      | 0.89   | 0.92     | 2084    |
| Purchase    | 0.54      | 0.72   | 0.62     | 382     |

**Overall Accuracy:** 0.86

#### Confusion Matrix  

 ![confusion_matrix_weighted](images/04_confusion_matrix_weighted.png)

- *Analysis:* The model correctly flagged 276 purchasing sessions and missed 106. It flagged 235 non-purchasing sessions incorrectly. This high recall on purchase class is often preferred in business contexts.

### SMOTE Model Performance (for comparison)

| Class       | Precision | Recall | F1-Score | Support |
|-------------|-----------|--------|----------|---------|
| No Purchase | 0.94      | 0.88   | 0.91     | 2084    |
| Purchase    | 0.51      | 0.67   | 0.58     | 382     |

**Overall Accuracy:** 0.85
#### Confusion Matrix  

 ![confusion_matrix_smote](images/05_confusion_matrix_smote.png)
- *Analysis:* SMOTE model performed similarly but had slightly lower recall for purchase class, missing more potential buyers than the chosen model.

## 🚀 Web Application

A user-friendly web app built using Streamlit deploys the trained model, scaler, and feature configurations.

### Features

- Intuitive interface with sliders and inputs for session metrics.  
- Real-time prediction of purchase intention (High/Low likelihood).  
- Displays model confidence in prediction.

## 📁 Project Structure

```
Day15_Purchase_Intention/
├── app.py                            # Streamlit web application
├── README.md                         # Project documentation
├── requirements.txt                  # Python dependencies
├── purchase_model.pkl                # Trained logistic regression model
├── scaler.pkl                        # Fitted StandardScaler object
├── model_columns.pkl                 # List of columns for the model
├── numerical_cols.pkl                # List of numerical columns for scaling
├── data/
│ ├── online_shoppers_intention.csv   # Original dataset from Kaggle
│ └── processed_shoppers_data.csv     # Data after encoding
├── images/                           # Visualizations (plots, etc.)
├── notebook/
├── 1_EDA_and_Preprocessing.ipynb     # Notebook for EDA and cleaning
└── 2_Model_Training.ipynb            # Notebook for model training and evaluation
```

## ⚙️ How to Run the Project Locally

1. **Clone the Repository:**
    ```
    git clone <repository-url>
    cd <repository-directory>
    ```

2. **Install Dependencies:**  
    Use a virtual environment, including `imbalanced-learn` for SMOTE:
    ```
    pip install -r requirements.txt
    ```

3. **Run the Streamlit App:**
    ```
    streamlit run app.py
    ```

4. **Open your browser** to the Streamlit URL (usually http://localhost:8501).
