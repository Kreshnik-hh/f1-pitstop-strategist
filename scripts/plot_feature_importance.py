import joblib, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

model = joblib.load('models_saved/XGBoost.pkl')
cols  = joblib.load('models_saved/feature_columns.pkl')

imp = model.feature_importances_ * 100
df = (pd.DataFrame({'Feature': cols, 'Importance': imp})
        .sort_values('Importance', ascending=False)
        .reset_index(drop=True))

# ---- CSV for exact values in thesis text ----
df.to_csv('outputs/Figura_2_importance.csv', index=False)
print(df.to_string(index=False))

# ---- Bar chart (top 15) ----
plt.figure(figsize=(10, 7))
sns.barplot(data=df.head(15), y='Feature', x='Importance', palette='viridis')
plt.title('Top 15 Karakteristika më të Rëndësishme (XGBoost)')
plt.xlabel('Rëndësia relative (%)')
plt.tight_layout()
plt.savefig('outputs/Figura_2_bar.png', dpi=300)

# ---- Pie chart (grouped) ----
groups = {
    'Safety Car':       df[df.Feature == 'SafetyCar'].Importance.sum(),
    'Përbërja e Gomave': df[df.Feature.str.startswith('Tyre_') & (df.Feature != 'TyreAge') & (df.Feature != 'TyreDegradation')].Importance.sum(),
    'Degradimi i Gomave': df[df.Feature == 'TyreDegradation'].Importance.sum(),
    'Temperatura e Asfaltit': df[df.Feature == 'TrackTemp'].Importance.sum(),
    'Karburanti':       df[df.Feature == 'FuelLoad'].Importance.sum(),
    'Xhiroja':          df[df.Feature.isin(['LapNumber','LapNumber_Squared'])].Importance.sum(),
    'Pit-stops':        df[df.Feature == 'PitStopCount'].Importance.sum(),
    'Pozicioni':        df[df.Feature.isin(['Position','Position_Normalized'])].Importance.sum(),
    'Të tjera':         df[~df.Feature.isin(['SafetyCar','TyreDegradation','TrackTemp','FuelLoad','LapNumber','LapNumber_Squared','PitStopCount','Position','Position_Normalized','TyreAge']) & ~df.Feature.str.startswith('Tyre_')].Importance.sum() + df[df.Feature == 'TyreAge'].Importance.sum(),
}
plt.figure(figsize=(8, 8))
plt.pie(groups.values(), labels=groups.keys(), autopct='%1.1f%%', startangle=90)
plt.title('Rëndësia e Grupuar sipas Kategorive')
plt.tight_layout()
plt.savefig('outputs/Figura_2_pie.png', dpi=300)