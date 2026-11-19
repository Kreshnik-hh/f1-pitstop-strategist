"""
Modul për trajnimin e modeleve të Mësimit Makinerik.
Përfshin: Linear Regression, Random Forest, XGBoost.
"""
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import joblib
import logging

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Klasa për trajnimin dhe vlerësimin e modeleve parashikuese."""

    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}

    def train_all(self, X_train, y_train, X_test, y_test):
        """Trajnon të tre modelet me GridSearchCV për tuning."""

        # ═══════════════════════════════════════════════════════
        # 1. REGRESION LINEAR (me StandardScaler)
        # ═══════════════════════════════════════════════════════
        logger.info("Trajnimi i Linear Regression...")
        print("Trajnimi i Linear Regression...")

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        lr = LinearRegression()
        lr.fit(X_train_scaled, y_train)
        self.models['LinearRegression'] = lr
        self.evaluate(lr, X_test_scaled, y_test, 'LinearRegression')

        # ═══════════════════════════════════════════════════════
        # 2. RANDOM FOREST me GridSearchCV
        # ═══════════════════════════════════════════════════════
        logger.info("Random Forest - GridSearchCV...")
        print("Random Forest - GridSearchCV...")

        param_grid_rf = {
            'n_estimators': [100, 200],
            'max_depth': [10, 15],
            'min_samples_split': [5, 10]
        }

        # Nën-mostër për shpejtësi (GridSearchCV është i ngadaltë)
        sample_size = min(50000, len(X_train))
        X_train_sample = X_train.iloc[:sample_size]
        y_train_sample = y_train.iloc[:sample_size]

        rf_base = RandomForestRegressor(random_state=42, n_jobs=-1)
        rf_grid = GridSearchCV(
            rf_base,
            param_grid_rf,
            cv=5,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1,
            verbose=0
        )
        rf_grid.fit(X_train_sample, y_train_sample)

        print(f"✅ RF parametrat më të mirë: {rf_grid.best_params_}")
        logger.info(f"RF parametrat më të mirë: {rf_grid.best_params_}")

        # Ritrajno me parametrat optimal në të gjithë dataset-in
        rf = RandomForestRegressor(
            **rf_grid.best_params_,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        self.models['RandomForest'] = rf
        self.evaluate(rf, X_test, y_test, 'RandomForest')

        # ═══════════════════════════════════════════════════════
        # 3. XGBOOST me GridSearchCV
        # ═══════════════════════════════════════════════════════
        logger.info("XGBoost - GridSearchCV...")
        print("XGBoost - GridSearchCV...")

        param_grid_xgb = {
            'n_estimators': [200, 300],
            'max_depth': [5, 7],
            'learning_rate': [0.05, 0.1],
        }

        xgb_base = xgb.XGBRegressor(random_state=42)
        xgb_grid = GridSearchCV(
            xgb_base,
            param_grid_xgb,
            cv=5,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1,
            verbose=0
        )
        xgb_grid.fit(X_train_sample, y_train_sample)

        print(f"✅ XGB parametrat më të mirë: {xgb_grid.best_params_}")
        logger.info(f"XGB parametrat më të mirë: {xgb_grid.best_params_}")

        # Ritrajno me parametrat optimal
        xgb_model = xgb.XGBRegressor(
            **xgb_grid.best_params_,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42
        )
        xgb_model.fit(X_train, y_train)
        self.models['XGBoost'] = xgb_model
        self.evaluate(xgb_model, X_test, y_test, 'XGBoost')

        return self.models

    def evaluate(self, model, X_test, y_test, name):
        """Vlerëson performancën e një modeli me RMSE, MAE, R²."""
        y_pred = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        self.results[name] = {
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2
        }

        print(f"{name} -> RMSE: {rmse:.4f}s | MAE: {mae:.4f}s | R²: {r2:.4f}")
        logger.info(f"{name} -> RMSE: {rmse:.4f}, R2: {r2:.4f}")

        return self.results[name]

    def save_all(self, path='models_saved/'):
        """Ruan të gjitha modelet dhe scaler-in në disk."""
        os.makedirs(path, exist_ok=True)

        for name, model in self.models.items():
            filepath = f"{path}{name}.pkl"
            joblib.dump(model, filepath)
            print(f"✅ U ruajt: {filepath}")

        # Ruaj scaler-in
        scaler_path = f"{path}scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        print(f"✅ U ruajt: {scaler_path}")

        logger.info(f"Modelet u ruajtën në {path}")

    def get_results(self):
        """Kthen rezultatet si DataFrame për raportim."""
        return pd.DataFrame(self.results).T