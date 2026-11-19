import joblib, pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.features.feature_engineer import clean_raw_laps, create_advanced_features, prepare_X_y

df_raw = pd.read_csv('data/f1_lap_data_train_full.csv')
df_features = create_advanced_features(clean_raw_laps(df_raw))
X, y = prepare_X_y(df_features)

mask = df_features.reset_index(drop=True)['Year'] <= 2023
X_test, y_test = X[~mask], y[~mask]

model = joblib.load('models_saved/XGBoost.pkl')
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"RMSE={rmse:.3f} | MAE={mae:.3f} | R²={r2:.3f} | N={len(y_test)}")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax = axes[0]
ax.scatter(y_test, y_pred, alpha=0.15, s=5, color='steelblue')
lo, hi = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
ax.plot([lo, hi], [lo, hi], 'r--', label='Vija ideale')
ax.set_xlabel('Koha aktuale e xhiros (s)')
ax.set_ylabel('Koha e parashikuar (s)')
ax.set_title(f'Parashikuar vs. Aktual\nRMSE={rmse:.3f}s | R²={r2:.3f}')
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1]
res = y_pred - y_test
ax.hist(res, bins=60, color='steelblue', edgecolor='black', alpha=0.7)
ax.axvline(0, color='red', linestyle='--')
ax.set_xlabel('Residuali (s)')
ax.set_ylabel('Frekuenca')
ax.set_title(f'Shpërndarja e Gabimeve\nMesatarja={res.mean():.3f}s | σ={res.std():.3f}s')
ax.grid(alpha=0.3)

plt.tight_layout(); plt.savefig('figura5_fixed.png', dpi=150)