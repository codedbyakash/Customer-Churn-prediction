# Customer Churn Prediction

A machine learning project that predicts customer churn using multiple classification models. The project includes exploratory data analysis, model training, and an interactive web application built with Streamlit.

##  Project Overview

Customer churn prediction is a critical business problem. This project builds and deploys machine learning models to predict which customers are likely to churn, enabling proactive retention strategies. The application supports three different prediction models:

- **Logistic Regression**: A baseline statistical model
- **Random Forest**: An ensemble learning approach
- **XGBoost**: A gradient boosting machine learning algorithm

##  Dataset

The project uses customer data including:
- **Customer Demographics**: Senior citizen status, partner, dependents
- **Service Information**: Internet service type, online security, tech support
- **Billing Details**: Monthly charges, total charges, contract type, payment method
- **Engagement Metrics**: Tenure (months), calculated features like average monthly spend

##  Project Structure

```
Customer-churn-prediction/
├── EDA.ipynb                      # Exploratory Data Analysis notebook
├── model_training.ipynb           # Model training and evaluation notebook
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Docker configuration for containerization
├── datasets/                      # Directory for data files
│   └── EDA_data.csv              # Training dataset
└── models/                        # Directory for trained model files
    ├── logistic_regression.pkl   # Trained logistic regression model
    ├── random_forest.pkl         # Trained random forest model
    ├── xgboost.pkl               # Trained XGBoost model
    └── scaler.pkl                # Feature scaler for preprocessing
```

## 🔧 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/VBV-py/Customer-churn-prediction.git
   cd Customer-churn-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

##  Dependencies

- **streamlit**: Web app framework for interactive visualizations
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning library
- **xgboost**: Gradient boosting framework
- **joblib**: Model serialization

##  Usage

### Running the Web Application

Start the Streamlit app:
```bash
streamlit run app.py
```

The app will launch in your default browser at `http://localhost:8501`

**Features:**
- Select between three different prediction models
- Input customer information through an intuitive interface
- Get real-time churn probability predictions
- View customer likelihood of churn

### Using Docker

Build and run the application in a Docker container:
```bash
docker build -t churn-prediction .
docker run -p 8501:8501 churn-prediction
```

##  Notebooks

### 1. EDA.ipynb (Exploratory Data Analysis)
- Data loading and cleaning
- Statistical summaries and distributions
- Correlation analysis
- Feature relationships with churn
- Data visualization and insights

### 2. model_training.ipynb (Model Training)
- Feature engineering and preprocessing
- Feature scaling and encoding
- Model training and evaluation
- Hyperparameter tuning
- Model comparison and selection
- Saving trained models and scalers

##  Models

All three models are trained and evaluated on the same dataset:

1. **Logistic Regression**
   - Fast and interpretable
   - Good for baseline comparison

2. **Random Forest**
   - Handles non-linear relationships
   - Feature importance analysis

3. **XGBoost**
   - State-of-the-art gradient boosting
   - Often provides best predictive performance

##  Feature Engineering

The project includes custom features:
- **avg_monthly_spend**: Calculated as Total Charges / (Tenure + 1)
- **tenure_group**: Categorical bins of customer tenure
- One-hot encoded categorical variables
- Standardized numerical features using StandardScaler

##  Live Application

The application is deployed and accessible at:
https://churn-prediction-app-1-0.onrender.com/

##  How to Use the App

1. **Select a Model**: Choose from Logistic Regression, Random Forest, or XGBoost
2. **Input Customer Data**:
   - Adjust tenure, monthly charges, and total charges using sliders
   - Select categorical features (senior citizen status, partner, dependents, etc.)
   - Choose contract type, internet service, and payment method
3. **Get Prediction**: Click the "Predict" button to see the churn probability
4. **Interpret Results**: The app displays the probability and whether the customer is likely to churn

##  Model Inputs

The prediction model requires the following customer information:
- Tenure (0-72 months)
- Monthly Charges ($20-$120)
- Total Charges (total lifetime spending)
- Senior Citizen status
- Partner status
- Dependents
- Internet Service type (DSL, Fiber optic, None)
- Online Security subscription
- Tech Support subscription
- Contract type (Month-to-month, One year, Two year)
- Paperless Billing preference
- Payment Method

##  Model Output

The app provides:
- **Churn Probability**: Percentage likelihood of customer churn (0-100%)
- **Classification**: Binary prediction (likely to churn / unlikely to churn)
- **Threshold**: Default threshold is 0.5 (50%)


##  Customization

To modify or retrain the models:

1. Update the dataset in `datasets/EDA_data.csv`
2. Run the analysis in `EDA.ipynb`
3. Retrain models in `model_training.ipynb`
4. Update the saved model files in the `models/` directory
5. Restart the Streamlit app

##  License

This project is open source. See LICENSE file for details.

##  Author

**VBV-py**




