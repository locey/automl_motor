# IPMSM Motor AutoML Training

An H2O AutoML-based training framework for Interior Permanent Magnet Synchronous Motor (IPMSM) performance prediction models.

## Project Overview

This project uses the H2O AutoML automated machine learning framework to train prediction models from motor structural parameters to performance metrics.

## Project Structure

```
automl_project/
├── data/                          # Data directory
│   └── A_V4_1500_normalized.csv  # Normalized dataset (1500 samples)
├── results/                       # Results output directory
│   ├── prediction_errors.png     # Prediction error visualization
│   ├── model_comparison.png      # Model performance comparison
│   ├── performance_summary.csv   # Performance summary table
│   └── training_report.txt       # Training report
├── models/                        # Model storage directory
├── train_automl.py               # Main training script
├── requirements.txt              # Python dependencies
└── README.md                     # This document
```

## Installation

```bash
pip install -r requirements.txt
```

### Main Dependencies
- **h2o**: H2O AutoML framework
- **pandas**: Data processing
- **numpy**: Numerical computation
- **matplotlib & seaborn**: Data visualization
- **scikit-learn**: Evaluation metrics

## Usage

### 1. Basic Usage

```bash
cd automl_project
python train_automl.py
```

### 2. Configuration Parameters

You can modify the following configurations in `train_automl.py`:

```python
# AutoML configuration
MAX_RUNTIME_SECS = 300  # Maximum training time per target (seconds)
MAX_MODELS = 20         # Maximum number of models

# Data splitting
test_size = 0.2         # Test set ratio
val_size = 0.1          # Validation set ratio
```

## Training Pipeline

1. **Data Loading**: Read normalized CSV data
2. **Data Splitting**: Training set (70%) / Validation set (10%) / Test set (20%)
3. **AutoML Training**: Train independent AutoML models for each target variable
4. **Model Evaluation**: Evaluate model performance on the test set
5. **Result Visualization**: Generate prediction error plots and performance comparison charts
6. **Save Output**: Save models, reports, and visualization results

## Output Results

### 1. Visualization Charts

#### prediction_errors.png
Contains 9 subplots, showing for each target:
- **Predicted vs Actual**: Scatter plot + perfect prediction line
- **Error Distribution**: Histogram
- **Residual Plot**: Residuals vs predicted values

#### model_comparison.png
Contains 2 subplots:
- **R² Comparison**: Bar chart of R² scores for three targets
- **RMSE Comparison**: Bar chart of RMSE for three targets

### 2. Data Files

#### performance_summary.csv
| Target | RMSE | MAE | R² | MAPE (%) |
|--------|------|-----|-------|----------|
| Torque | ... | ... | ... | ... |
| pkavg | ... | ... | ... | ... |
| avgCoreLoss(mW) | ... | ... | ... | ... |

#### training_report.txt
Contains detailed training configuration and performance metrics

### 3. Model Files

Trained H2O models are saved in the `models/` directory and can be used for subsequent predictions

## Evaluation Metrics

- **RMSE** (Root Mean Squared Error): Root mean squared error
- **MAE** (Mean Absolute Error): Mean absolute error
- **R²** (R-squared): Coefficient of determination
- **MAPE** (Mean Absolute Percentage Error): Mean absolute percentage error

## H2O AutoML Features

- **Automatic Model Selection**: Automatically tries multiple algorithms (GLM, GBM, XGBoost, Deep Learning, etc.)
- **Automatic Hyperparameter Tuning**: Automatically optimizes model hyperparameters
- **Ensemble Learning**: Automatically builds Stacked Ensemble models
- **Leaderboard**: Automatically ranks all models by performance

## Notes

1. **Memory Requirements**: H2O allocates 8GB memory upon initialization, ensure your system has sufficient memory
2. **Training Time**: Default training time is 5 minutes per target, approximately 15 minutes total
3. **Data Quality**: Ensure input data is properly normalized
4. **Java Dependency**: H2O requires Java 8+ runtime environment

## Troubleshooting

### Issue: H2O Cannot Start
```bash
# Check Java version
java -version

# If Java is not installed, install OpenJDK
sudo apt-get install openjdk-11-jdk
```

### Issue: Insufficient Memory
Modify the memory configuration in `train_automl.py`:
```python
h2o.init(max_mem_size="4G")  # Reduce to 4GB
```

## Extended Usage

### Loading Trained Models for Prediction

```python
import h2o
import pandas as pd

# Initialize H2O
h2o.init()

# Load model
model = h2o.load_model('models/[model_id]')

# Prepare new data
new_data = pd.DataFrame({...})
new_data_h2o = h2o.H2OFrame(new_data)

# Predict
predictions = model.predict(new_data_h2o)
print(predictions)
```
