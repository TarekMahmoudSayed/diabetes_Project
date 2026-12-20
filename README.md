# Predicting Diabetes with KNN

End-to-end classification project on the Pima Indians Diabetes dataset (768 patients, 8 measurements): handling hidden missing values, outlier capping, EDA, feature scaling, and a K-Nearest Neighbors model.

**Team:** AbdulRahman Ramadan, Tarek Mahmoud, Ziyad Ahmed, Salouma Adel, Abdelrahman Sherif

## Data question
Can routine measurements (glucose, BMI, blood pressure, insulin, skin thickness, age, pregnancies, family history) predict whether a woman aged 21+ has diabetes? The result helps decide which patients to call in first for a confirmatory test.

## Key findings
- Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are hidden missing values (49% of Insulin, 30% of SkinThickness).
- Glucose is the strongest signal (correlation 0.49): 7% diabetic below 100 vs 59% at 126 or above.
- KNN (k = 5) reaches **71.9% accuracy** vs a **65.1% baseline**, but misses about 45% of diabetic patients (recall 0.55). It should be used for ranking only, not for diagnosis.

## Files
- `diabetes_analysis.ipynb`: the full analysis (run it with Restart & Run All)
- `data/diabetes_raw.csv`: original data
- `data/diabetes_clean.csv`: cleaned data produced by the notebook

## How to run
```
pip install pandas numpy scikit-learn
jupyter notebook diabetes_analysis.ipynb
```
