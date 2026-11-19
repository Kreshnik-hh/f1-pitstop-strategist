
"""
Skripti për mbledhjen e të dhënave historike të F1.
Ekzekuto vetëm një herë: python collect_data.py
"""
from src.data_pipeline.batch_collector import create_full_training_dataset
from src.utils.fastf1_setup import setup_fastf1
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

if __name__ == "__main__":
    print("=" * 60)
    print("MBLEDHJA E TË DHËNAVE TË F1 (2018-2025)")
    print("Kjo mund të zgjasë 10-30 minuta varësisht nga lidhja.")
    print("=" * 60)

    setup_fastf1()
    df = create_full_training_dataset()

    print("=" * 60)
    print(f"PËRFUNDOI! U mblodhën {len(df)} rreshta.")
    print("Skedari: data/f1_lap_data_train_full.csv")
    print("=" * 60)