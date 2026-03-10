# Credit Risk Prediction System

A machine learning system for predicting credit risk using the German Credit Data dataset. This project implements multiple classification algorithms with comprehensive evaluation metrics to assess loan applicant creditworthiness.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Model Performance](#model-performance)
- [Technologies Used](#technologies-used)
- [Results](#results)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project addresses the critical business problem of credit risk assessment. By analyzing historical credit data, the system predicts whether a loan applicant is likely to be a good or bad credit risk. The solution employs:

- Automated preprocessing pipelines
- Multiple machine learning algorithms
- Cross-validation for robust evaluation
- Comprehensive performance metrics

**Business Impact:** Helps financial institutions make data-driven lending decisions, reducing default rates and improving portfolio quality.

## ✨ Features

- **Data Preprocessing Pipeline**
  - Automatic handling of categorical and numerical features
  - StandardScaler for numerical features
  - OneHotEncoder for categorical features
  - Handle unknown categories gracefully

- **Multiple ML Models**
  - Logistic Regression (baseline)
  - Decision Trees
  - Random Forest
  - Gradient Boosting
  - XGBoost
  - Support Vector Machines
  - K-Nearest Neighbors
  - Naive Bayes

- **Comprehensive Evaluation**
  - Accuracy, Precision, Recall, F1-Score
  - ROC-AUC score
  - Confusion Matrix
  - Cross-validation scores
  - Model comparison framework

- **Production-Ready**
  - Modular code structure
  - Model persistence (pickle)
  - Well-documented notebook
  - Reproducible results

## 📊 Dataset

**Source:** German Credit Data

**Description:** Contains information about 1000 loan applicants with 20 attributes and a binary classification target.

### Features

**Numerical Features:**
- `credit_amount`: The amount of credit requested

**Categorical Features:**
- `status_account`: Status of existing checking account
- `credit_history`: Credit history
- `purpose`: Purpose of the loan
- `status_savings`: Status of savings account/bonds
- `years_employment`: Present employment since
- `status_and_sex`: Personal status and sex
- `secondary_obligor`: Other debtors / guarantors
- `collateral`: Property
- `other_installment_plans`: Other installment plans
- `housing`: Housing
- `job`: Job type
- `telephone`: Telephone registration
- `is_foreign_worker`: Foreign worker status

**Target Variable:**
- `target`: 1 = Good credit risk, 0 = Bad credit risk

### Data Statistics
- **Total Samples:** 1000
- **Features:** 20
- **Class Distribution:** (Check notebook for exact distribution)

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) Google Colab or Jupyter Notebook

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/credit-risk-prediction.git
cd credit-risk-prediction
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install required packages**
```bash
pip install -r requirements.txt
```

### Requirements

Create a `requirements.txt` file with:

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
jupyter>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

Or install packages individually:
```bash
pip install pandas numpy scikit-learn xgboost jupyter matplotlib seaborn
```

## 🚀 Usage

### Option 1: Jupyter Notebook

1. Launch Jupyter Notebook:
```bash
jupyter notebook
```

2. Open `credit_risk_prediction_system.ipynb`

3. Run all cells sequentially (Cell → Run All)

### Option 2: Google Colab

1. Upload the notebook to Google Drive
2. Open with Google Colab
3. Update the data path:
```python
df = pd.read_csv("path/to/your/german_credit_data.csv")
```
4. Run all cells

### Option 3: Python Script

Convert the notebook to a Python script:
```bash
jupyter nbconvert --to script credit_risk_prediction_system.ipynb
python credit_risk_prediction_system.py
```

### Making Predictions

After training the model:

```python
# Load the saved model
import pickle
with open('credit_risk_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare new data (same format as training data)
new_applicant = pd.DataFrame({
    'status_account': ['A11'],
    'credit_amount': [5000],
    'credit_history': ['A34'],
    # ... other features
})

# Make prediction
prediction = model.predict(new_applicant)
probability = model.predict_proba(new_applicant)[:, 1]

print(f"Credit Risk: {'Good' if prediction[0] == 1 else 'Bad'}")
print(f"Confidence: {probability[0]:.2%}")
```

## 📁 Project Structure

```
credit-risk-prediction/
│
├── credit_risk_prediction_system.ipynb    # Main notebook
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── data/
│   └── german_credit_data.csv            # Dataset
├── models/
│   └── credit_risk_model.pkl             # Saved model
├── notebooks/
│   └── exploratory_analysis.ipynb        # EDA (optional)
└── src/
    ├── preprocessing.py                   # Data preprocessing functions
    ├── models.py                          # Model definitions
    └── utils.py                           # Utility functions
```

## 📈 Model Performance

### Baseline Model (Logistic Regression)

| Metric | Score |
|--------|-------|
| Accuracy | ~0.75 |
| ROC-AUC | ~0.77 |
| Precision | ~0.78 |
| Recall | ~0.89 |
| F1-Score | ~0.83 |

**Cross-Validation:** 5-fold CV with mean ROC-AUC score

### Model Comparison

The notebook includes a comparison of 8 different models:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- SVM
- K-Nearest Neighbors
- Naive Bayes

*Run the notebook to see detailed comparison results.*

### ROC-AUC Interpretation
- **0.5:** Random guessing
- **0.7:** Acceptable performance
- **0.8:** Good performance
- **0.9+:** Excellent performance

## 🛠️ Technologies Used

- **Python 3.8+**: Programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Scikit-learn**: Machine learning library
  - Preprocessing (StandardScaler, OneHotEncoder)
  - Models (LogisticRegression, RandomForest, etc.)
  - Metrics (accuracy, ROC-AUC, confusion matrix)
- **XGBoost**: Gradient boosting framework
- **Jupyter Notebook**: Interactive development environment

## 📊 Results

### Key Findings

1. **Model Performance:** The system achieves good predictive performance with ROC-AUC scores above 0.75
2. **Feature Importance:** Credit history and account status are strong predictors
3. **Class Balance:** Dataset is relatively balanced, minimizing bias concerns
4. **Cross-Validation:** Consistent performance across folds indicates good generalization

### Business Insights

- **Risk Factors:** Applicants with poor credit history and low account balances pose higher risk
- **Approval Recommendations:** Use probability thresholds to balance acceptance rate and default risk
- **Cost-Benefit Analysis:** Adjust decision threshold based on business objectives

## 🔮 Future Improvements

### Technical Enhancements
- [ ] Implement SMOTE for handling class imbalance
- [ ] Add hyperparameter tuning (GridSearchCV, Optuna)
- [ ] Feature engineering (interaction terms, polynomial features)
- [ ] Deep learning models (Neural Networks)
- [ ] Ensemble methods (stacking, blending)
- [ ] SHAP values for model interpretability

### Production Readiness
- [ ] Create REST API (Flask/FastAPI)
- [ ] Add model monitoring and drift detection
- [ ] Implement A/B testing framework
- [ ] Add data validation (Great Expectations)
- [ ] CI/CD pipeline setup
- [ ] Containerization (Docker)

### Business Features
- [ ] Interactive dashboard (Streamlit/Dash)
- [ ] What-if scenario analysis
- [ ] Automated reporting
- [ ] Integration with loan processing systems
- [ ] Regulatory compliance features (GDPR, Fair Lending)

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Contribution Guidelines
- Follow PEP 8 style guide
- Add unit tests for new features
- Update documentation as needed
- Ensure all tests pass before submitting PR

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👥 Authors

- **Your Name** - *Initial work* - [YourGitHub](https://github.com/yourusername)

## 🙏 Acknowledgments

- German Credit Data dataset providers
- Scikit-learn community
- Open source ML community

## 📧 Contact

For questions or collaboration opportunities:
- Email: your.email@example.com
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)
- GitHub: [@yourusername](https://github.com/yourusername)

## 📚 References

1. [German Credit Data Documentation](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))
2. [Scikit-learn Documentation](https://scikit-learn.org/)
3. [Credit Risk Modeling Best Practices](https://www.risk.net/)

---

**Note:** This is an educational project for learning machine learning. For production use in financial institutions, ensure compliance with all relevant regulations and implement proper risk management practices.

## ⚠️ Disclaimer

This model is for educational and research purposes only. It should not be used as the sole basis for credit decisions without proper validation, regulatory approval, and risk assessment. Always consult with financial and legal experts before implementing automated credit decision systems.
