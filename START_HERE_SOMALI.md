# Halkan ka bilow — Banking77 Final Project

## 1. Dataset-ka waa ku dhex jiraa ZIP-ka

Gudaha `dataset/` waxaad ka heli doontaa:
- `train.csv` — 10,003 customer messages
- `test.csv` — 3,080 customer messages

Labada CSV ee aad soo dirtay ayaan project-ka ku dhex daray. Waxay leeyihiin columns `text`, `label`, iyo `label_text`. Script-ku wuxuu `label_text` u aqoonsanayaa category-ga uu model-ku saadaalinayo.

`dev.csv` kuma darin sababtoo ah waa nuqul isku mid ah oo `test.csv` ah.

## 2. Rakib packages-ka

PowerShell ka fur gudaha folder-ka project-ka, kadib qor:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 3. Orod project-ka oo dhan

```powershell
python run_all.py
```

`run_all.py` wuxuu:
1. Akhriyaa train.csv iyo test.csv.
2. Nadiifiyaa qoraallada, kuna beddelaa `label_text` → `category`.
3. Abuuraa clean_train.csv iyo clean_test.csv.
4. Sameeyaa training/validation split gudaha train set-ka; test set-ka lama taabto inta model la dooranayo.
5. Tababaraa oo isbarbardhigaa 4 TF-IDF approaches.
6. Doortaa model-ka ugu fiican validation macro-F1.
7. Qiimeeyaa models-ka official test set-ka.
8. Kaydiyaa best_model.joblib iyo natiijooyinka.
9. Buuxiyaa project_paper.md xogta dhabta ah ee run-kan.

## 4. Natiijooyinka

Ka eeg `results/output.txt`, `results/validation_comparison.csv`, `results/test_comparison.csv`, `results/confusion_matrix.png`, `results/error_analysis.csv` iyo `results/new_message_predictions.csv`.

## 5. Tijaabi fariin cusub

```powershell
python src/predict.py "I forgot my passcode and cannot log in."
```

## 6. Ka hor gudbinta

- Akhri README iyo project_paper.md.
- Hubi in paper-ku leeyahay magacaaga saxda ah.
- Faham sababta macro-F1 loogu isticmaalay doorashada model-ka.
- Ilaali dataset attribution-ka PolyAI iyo CC BY 4.0.
- Ha gelin `.venv` GitHub.
