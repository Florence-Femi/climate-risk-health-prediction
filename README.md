# climate-risk-health-prediction
Machine learning solution for Zindi's Climate Risk and Health Prediction Challenge: predicting whether a recorded death falls into a climate-sensitive category, using demographic, location and climate data.



# Climate Risk and Health Prediction

My solution to Zindi's Climate Risk and Health Prediction Challenge: predicting whether a recorded death falls into a climate-sensitive category.

## Data
Provided through Zindi and not included in this repository: [https://zindi.world/competitions/climate-risk-health-prediction-challenge]

- Training set: 3,146 records
- Test set: 1,030 records
- Files used: `Train.csv`, `Test.csv`, `climate_features.csv`

## Approach
- **Features:** 34 in total, covering demographics, location, date and climate, plus age-temperature, longitude-temperature, year-NDVI and month features.
- **Model:** equal blend of XGBoost and LightGBM.
- **Validation:** stratified 5-fold cross-validation.

## Results
Cross-validation score (0.6 × F1 + 0.4 × ROC-AUC): **0.8214**

This estimate is probably optimistic, because the same folds were used to choose features, settings and blend weights.

## Files
- `train.py`: trains the final model and creates the submission file
- `requirements.txt`: Python libraries needed
- `climate-risk-health-prediction (2).ipynb`: exploration and experiments

## How to run
1. Download the data from Zindi into a `data/` folder.
2. Install the libraries: `pip install -r requirements.txt`
3. Run: `python train.py`

Results may differ slightly between library versions.
