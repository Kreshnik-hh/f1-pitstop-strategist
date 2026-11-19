import joblib
import pandas as pd

model = joblib.load('models_saved/XGBoost.pkl')
cols = joblib.load('models_saved/feature_columns.pkl')

importances = model.feature_importances_
df = pd.DataFrame({
    'Feature': cols,
    'Importance_%': (importances * 100).round(2)
}).sort_values('Importance_%', ascending=False)

print(df.to_string(index=False))
print(f"\nTotal: {df['Importance_%'].sum():.2f}%")