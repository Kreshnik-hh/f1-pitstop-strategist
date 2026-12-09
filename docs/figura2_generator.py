"""
Klasa për gjenerimin e Figurës 2: Rëndësia e Karakteristikave.
Mund të përdoret për XGBoost ose Random Forest (ose çdo model me feature_importances_).
Ekzekuto: python docs/figura2_generator.py
"""
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


class FeatureImportanceFigure:
    """
    Klasa për gjenerimin e Figurës 2 (Bar Chart + Pie Chart + Combined).
    Mund të përdoret për çdo model që ekspozon `feature_importances_`.
    """

    def __init__(self, model_path, feature_columns_path, output_dir='outputs'):
        self.model_path = model_path
        self.feature_columns_path = feature_columns_path
        self.output_dir = output_dir
        self.model = None
        self.feature_columns = None
        self.df_imp = None
        self.groups = None

        os.makedirs(output_dir, exist_ok=True)

    # ═══════════════════════════════════════════════════════════
    # 1. NGARKO MODELIN
    # ═══════════════════════════════════════════════════════════
    def load(self):
        """Ngarko modelin dhe listën e veçorive."""
        print(f"Duke ngarkuar modelin: {self.model_path}")
        self.model = joblib.load(self.model_path)
        self.feature_columns = joblib.load(self.feature_columns_path)
        print(f"✅ Modeli u ngarkua. {len(self.feature_columns)} veçori.")
        return self

    # ═══════════════════════════════════════════════════════════
    # 2. NXIRR RËNDËSINË E VEÇORIVE
    # ═══════════════════════════════════════════════════════════
    def extract_importance(self):
        """Nxjerr rëndësinë e veçorive nga modeli."""
        if self.model is None:
            raise RuntimeError("Thirr load() fillimisht.")

        imp = self.model.feature_importances_ * 100
        self.df_imp = (
            pd.DataFrame({'Feature': self.feature_columns, 'Importance': imp})
            .sort_values('Importance', ascending=False)
            .reset_index(drop=True)
        )

        # Ruaj CSV për vlerat e sakta në tezë
        csv_path = os.path.join(self.output_dir, 'Figura_2_RF_importance.csv')
        self.df_imp.to_csv(csv_path, index=False)
        print(f"\n✅ CSV u ruajt: {csv_path}")
        print("\n" + self.df_imp.to_string(index=False))

        return self.df_imp

    # ═══════════════════════════════════════════════════════════
    # 3. NDRTO GRUPET (për pie chart)
    # ═══════════════════════════════════════════════════════════
    def _build_groups(self):
        """Ndërton grupet e rëndësisë sipas kategorive."""
        df = self.df_imp
        groups = {
            'Safety Car': df[df.Feature == 'SafetyCar'].Importance.sum(),
            'Përbërja e Gomave': df[
                df.Feature.str.startswith('Tyre_') &
                (df.Feature != 'TyreAge') &
                (df.Feature != 'TyreDegradation')
            ].Importance.sum(),
            'Degradimi i Gomave': df[df.Feature == 'TyreDegradation'].Importance.sum(),
            'Temperatura e Asfaltit': df[df.Feature == 'TrackTemp'].Importance.sum(),
            'Karburanti': df[df.Feature == 'FuelLoad'].Importance.sum(),
            'Xhiroja': df[df.Feature.isin(['LapNumber', 'LapNumber_Squared'])].Importance.sum(),
            'Pit-stops': df[df.Feature == 'PitStopCount'].Importance.sum(),
            'Pozicioni': df[df.Feature.isin(['Position', 'Position_Normalized'])].Importance.sum(),
            'Ritmi Bazë i Stintit': df[df.Feature == 'StintBaselinePace'].Importance.sum(),
            'Të tjera': (
                df[
                    ~df.Feature.isin([
                        'SafetyCar', 'TyreDegradation', 'TrackTemp', 'FuelLoad',
                        'LapNumber', 'LapNumber_Squared', 'PitStopCount',
                        'Position', 'Position_Normalized', 'TyreAge',
                        'StintBaselinePace'
                    ]) & ~df.Feature.str.startswith('Tyre_')
                ].Importance.sum() +
                df[df.Feature == 'TyreAge'].Importance.sum()
            ),
        }
        # Filtro kategoritë me vlerë zero
        self.groups = {k: v for k, v in groups.items() if v > 0}
        return self.groups

    # ═══════════════════════════════════════════════════════════
    # 4. BAR CHART (Top 15) - i veçantë
    # ═══════════════════════════════════════════════════════════
    def plot_bar_chart(self, model_name='Random Forest'):
        """Gjeneron bar chart me top 15 veçoritë më të rëndësishme."""
        if self.df_imp is None:
            raise RuntimeError("Thirr extract_importance() fillimisht.")

        plt.figure(figsize=(10, 7))
        sns.barplot(
            data=self.df_imp.head(15),
            y='Feature',
            x='Importance',
            palette='viridis',
            hue='Feature',
            legend=False
        )
        plt.title(f'Top 15 Karakteristika më të Rëndësishme ({model_name})')
        plt.xlabel('Rëndësia relative (%)')
        plt.ylabel('Karakteristika')
        plt.tight_layout()

        bar_path = os.path.join(self.output_dir, 'Figura_2_RF_bar.png')
        plt.savefig(bar_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n✅ Bar chart u ruajt: {bar_path}")
        return bar_path

    # ═══════════════════════════════════════════════════════════
    # 5. PIE CHART - i veçantë
    # ═══════════════════════════════════════════════════════════
    def plot_pie_chart(self, model_name='Random Forest'):
        """Gjeneron pie chart me rëndësinë e grupuar sipas kategorive."""
        if self.df_imp is None:
            raise RuntimeError("Thirr extract_importance() fillimisht.")

        if self.groups is None:
            self._build_groups()

        plt.figure(figsize=(8, 8))
        plt.pie(
            self.groups.values(),
            labels=self.groups.keys(),
            autopct='%1.1f%%',
            startangle=90,
            colors=plt.cm.Set3.colors if len(self.groups) <= 12 else None,
            textprops={'fontsize': 10},
            wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
        )
        plt.title(f'Rëndësia e Grupuar sipas Kategorive ({model_name})')
        plt.tight_layout()

        pie_path = os.path.join(self.output_dir, 'Figura_2_RF_pie.png')
        plt.savefig(pie_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Pie chart u ruajt: {pie_path}")
        return pie_path

    # ═══════════════════════════════════════════════════════════
    # 6. ⭐ IMЕЖ I KOMBINUAR (Figura 2 për tezë)
    # ═══════════════════════════════════════════════════════════
    def plot_combined(self, model_name='Random Forest'):
        """
        Krijon një imazh të vetëm me bar chart (majtas) dhe pie chart (djathtas).
        Ky është imazhi që duhet të përdoret për Figurën 2 në tezë.
        """
        if self.df_imp is None:
            raise RuntimeError("Thirr extract_importance() fillimisht.")

        if self.groups is None:
            self._build_groups()

        # Krijo figurën me dy subplots (2:1 raport)
        fig, (ax1, ax2) = plt.subplots(
            1, 2,
            figsize=(18, 8),
            gridspec_kw={'width_ratios': [2, 1]}
        )

        # ─────────────────────────────────────────────────────
        # GRAFIKU I MAJTË: Bar Chart me ngjyra të kushtëzuara
        # ─────────────────────────────────────────────────────
        top15 = self.df_imp.head(15).copy()

        bar_colors = []
        for feat in top15['Feature']:
            if feat.startswith('Tyre_') and feat not in ('TyreAge', 'TyreDegradation'):
                bar_colors.append('#8B4513')  # Kafe për gomat
            elif feat == 'TyreDegradation':
                bar_colors.append('#8B4513')  # Kafe e errët për degradimin
            elif feat == 'SafetyCar':
                bar_colors.append('#FF1801')  # E kuqe për safety car
            elif feat == 'StintBaselinePace':
                bar_colors.append('#00A650')  # E gjelbër për ritmin bazë
            elif feat == 'TrackTemp':
                bar_colors.append('#0090FF')  # Blu për temperaturën
            else:
                bar_colors.append('#0090FF')

        bars = ax1.barh(
            range(len(top15)),
            top15['Importance'],
            color=bar_colors,
            edgecolor='black',
            linewidth=1.2
        )

        ax1.set_yticks(range(len(top15)))
        ax1.set_yticklabels(top15['Feature'], fontsize=11)
        ax1.invert_yaxis()
        ax1.set_xlabel('Rëndësia relative (%)', fontsize=12, fontweight='bold')
        ax1.set_title(
            f'Top 15 Karakteristika më të Rëndësishme\n(Modeli {model_name})',
            fontsize=13, fontweight='bold'
        )

        # Vlerat mbi bare
        for bar, val in zip(bars, top15['Importance']):
            ax1.text(
                val + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f'{val:.2f}%',
                va='center',
                fontsize=10,
                fontweight='bold'
            )

        ax1.grid(True, axis='x', alpha=0.3)
        ax1.set_xlim(0, top15['Importance'].max() * 1.15)

        # ─────────────────────────────────────────────────────
        # GRAFIKU I DJATHTË: Pie Chart
        # ─────────────────────────────────────────────────────
        cat_colors = [
            '#FF1801', '#FFD700', '#00A650', '#0090FF',
            '#FF8C00', '#8B4513', '#34495E', '#95A5A6',
            '#DC143C', '#6B8E23'
        ]

        wedges, texts, autotexts = ax2.pie(
            self.groups.values(),
            labels=self.groups.keys(),
            autopct='%1.1f%%',
            startangle=90,
            colors=cat_colors[:len(self.groups)],
            textprops={'fontsize': 10, 'fontweight': 'bold'},
            wedgeprops={'edgecolor': 'black', 'linewidth': 1.5}
        )

        for at in autotexts:
            at.set_color('white')
            at.set_fontweight('bold')
            at.set_fontsize(10)

        ax2.set_title(
            'Rëndësia e Grupuar\nsipas Kategorive',
            fontsize=13, fontweight='bold'
        )

        # ─────────────────────────────────────────────────────
        # TITULLI KRYESOR
        # ─────────────────────────────────────────────────────
        plt.suptitle(
            f'Figura 2. Rëndësia e Karakteristikave për Modelin {model_name}',
            fontsize=14, fontweight='bold', y=1.02
        )

        plt.tight_layout()

        combined_path = os.path.join(self.output_dir, 'Figura_2_RF_COMBINED.png')
        plt.savefig(combined_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"\n⭐ Imazhi i kombinuar u ruajt: {combined_path}")
        return combined_path

    # ═══════════════════════════════════════════════════════════
    # 7. GJENERO TË GJITHA
    # ═══════════════════════════════════════════════════════════
    def generate_all(self, model_name='Random Forest'):
        """Krijon bar chart, pie chart, dhe imazhin e kombinuar."""
        self.load()
        self.extract_importance()
        self.plot_bar_chart(model_name)
        self.plot_pie_chart(model_name)
        self.plot_combined(model_name)

        print("\n" + "=" * 60)
        print("✅ TË GJITHA FIGURAT U GJENERUAN ME SUKSES")
        print("=" * 60)
        print(f"\n📁 Skedarët e krijuar në {self.output_dir}/:")
        print(f"   • Figura_2_RF_bar.png        (bar chart i veçantë)")
        print(f"   • Figura_2_RF_pie.png        (pie chart i veçantë)")
        print(f"   • Figura_2_RF_COMBINED.png   ⭐ (PËRDOR KËTË NË TEZË)")
        print(f"   • Figura_2_RF_importance.csv (vlerat për §7.2)")
        print("=" * 60)
        return self


# ═══════════════════════════════════════════════════════════════
# EKZEKUTIMI KRYESOR
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("GJENERIMI I FIGURËS 2 — RANDOM FOREST")
    print("=" * 60)

    FeatureImportanceFigure(
        model_path='models_saved/RandomForest.pkl',
        feature_columns_path='models_saved/feature_columns.pkl',
        output_dir='outputs'
    ).generate_all(model_name='Random Forest')