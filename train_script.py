"""
Skripti për trajnimin e modeleve.
Ekzekuto: python train_script.py
"""
import pandas as pd
import logging
import joblib
import os
from src.features.feature_engineer import clean_raw_laps, create_advanced_features, prepare_X_y
from src.models.model_trainer import ModelTrainer

logging.basicConfig(level=logging.INFO)

def main():
    print("Duke ngarkuar të dhënat...")
    df_raw = pd.read_csv('data/f1_lap_data_train_full.csv')
    print(f"U ngarkuan {len(df_raw)} rreshta")

    print("Duke pastruar të dhënat...")
    df_clean = clean_raw_laps(df_raw)

    print("Duke krijuar karakteristikat...")
    df_features = create_advanced_features(df_clean)
    X, y = prepare_X_y(df_features)
    print(f"Karakteristikat: {X.shape[1]}, Mostrat: {X.shape[0]}")

    os.makedirs('models_saved', exist_ok=True)
    feature_columns_list = list(X.columns)
    joblib.dump(feature_columns_list, 'models_saved/feature_columns.pkl')

    # 3. Ndarja KRONOLOGJIKE: Train (<=2022), Validation (2023), Test (2024-2025)
    df_features_reset = df_features.reset_index(drop=True)
    X_reset = X.reset_index(drop=True)
    y_reset = y.reset_index(drop=True)

    train_mask = df_features_reset['Year'] <= 2022
    val_mask   = df_features_reset['Year'] == 2023
    test_mask  = df_features_reset['Year'] >= 2024

    X_train, y_train = X_reset[train_mask], y_reset[train_mask]
    X_val, y_val     = X_reset[val_mask], y_reset[val_mask]
    X_test, y_test   = X_reset[test_mask], y_reset[test_mask]

    print(f"Trajnim (2018-2022): {len(X_train)}")
    print(f"Validim (2023): {len(X_val)}")
    print(f"Testim (2024-2025): {len(X_test)}")

    print("\nDuke trajnuar modelet...")
    trainer = ModelTrainer(X_train, y_train)
    # Modelet trajnohen mbi Train dhe vlerësohen fillimisht mbi Validation
    trainer.train_all(X_train, y_train, X_val, y_val)

    trainer.save_all()

if __name__ == "__main__":
    main()