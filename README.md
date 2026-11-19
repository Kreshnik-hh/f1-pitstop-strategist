\# F1 PitStop AI Strategist — Bachelor Thesis Code



\*\*Autor:\*\* Kreshnik Hoti  

\*\*Mentor:\*\* Prof. Ass. Dr. Rrezart Prebreza  

\*\*Institucion:\*\* UNI-Universum International College  

\*\*Viti:\*\* 2026



\## Përshkrimi



Ky repositor përmban kodin e plotë për sistemin inteligjent të rekomandimit dhe mbështetjes së vendimeve për optimizimin e strategjisë së garës në Formula 1.



\## Struktura e Projektit

f1-pitstop-strategist/

├── data/ # Dataset (nuk është i përfshirë — shkarkohet nga FastF1)

├── models\_saved/ # Modelet e trajnuara (.pkl)

├── src/ # Kodi burimor

│ ├── data\_pipeline/ # Ekstraktimi i të dhënave

│ ├── features/ # Feature engineering

│ ├── models/ # Trajnimi i modeleve

│ ├── strategy/ # Simulatori i strategjive

│ └── utils/ # Ndihmës (formatim, cache)

├── scripts/ # Skriptet e ekzekutimit

│ ├── backtest\_strategies.py # Kalibrimi i bias-it + vlerësimi

│ ├── statistical\_tests.py # Testet statistikore

│ ├── export\_model\_comparison\_table.py

│ ├── export\_per\_race\_table.py

│ ├── plot\_feature\_importance.py

│ └── plot\_pred\_vs\_actual.py

├── app.py # Dashboard Streamlit

├── collect\_data.py # Mbledhja e të dhënave

├── train\_script.py # Trajnimi i modeleve

├── requirements.txt

└── README.md



## Ndarja e të Dhënave (Data Split)



| Set | Sezonet | Rreshta | Përdorimi |

|---|---|---|---|

| \*\*Trajnim\*\* | 2018–2022 | 82,744 | Trajnimi i modeleve |

| \*\*Validim\*\* | 2023 | 21,825 | \*\*Vetëm për llogaritjen e bias-it\*\* |

| \*\*Testim\*\* | 2024–2025 | 22,076 | Vlerësimi përfundimtar i strategjive |



\*\*Shënim i rëndësishëm:\*\* Test set-i NUK është përdorur për kalibrim. Kalibrimi i bias-it (`mean(y\_val − ŷ\_val)` = −3.875 s/xhiro) është llogaritur \*\*vetëm\*\* mbi validimin 2023, dhe aplikuar më pas në test set-in 2024–2025.



\## Riprodhueshmëria — Hapat për të Ekzekutuar



```bash

\# 1. Klono repositorin

git clone https://github.com/USERNAME/f1-pitstop-strategist.git

cd f1-pitstop-strategist



\# 2. Krijo virtual environment

python -m venv .venv

source .venv/bin/activate    # Linux/Mac

.venv\\Scripts\\Activate.ps1   # Windows PowerShell



\# 3. Instalo varësitë

pip install -r requirements.txt



\# 4. Mblidh të dhënat nga FastF1 (10–30 minuta)

python collect\_data.py



\# 5. Trajno modelet (5–15 minuta)

python train\_script.py



\# 6. Llogarit bias-in dhe ekzekuto backtest (5–10 minuta)

python scripts/backtest\_strategies.py



\# 7. Testet statistikore

python scripts/statistical\_tests.py



\# 8. Gjenero figurat

python scripts/plot\_feature\_importance.py

python scripts/plot\_pred\_vs\_actual.py



\# 9. Nis dashboard-in

streamlit run app.py


Verifikimi i Data Leakage



Test set-i (2024–2025) nuk është përdorur në asnjë hap të kalibrimit:



Kalibrimi i bias-it → scripts/backtest\_strategies.py, rreshtat 27–33

(val\_mask = df\_feat\['Year'] == 2023)



Vlerësimi përfundimtar → scripts/backtest\_strategies.py, rreshtat 41–47

(TEST\_RACES = \[(2024, ...), (2025, ...)])



Testet statistikore → scripts/statistical\_tests.py, rreshti 65

(test\_mask = df\_feat\['Year'] >= 2024)





Versionet e Librarive



Shih requirements.txt për listën e plotë. 


Kontakt

Për pyetje: kreshnik.hoti@student.uni-universum.org / pkreshnikhhh@gmail.com

