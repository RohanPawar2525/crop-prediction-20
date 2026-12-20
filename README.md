# Crop Yield Outlook — Streamlit deployment

## 1. Repository structure

Keep the repository exactly like this:

```text
crop-yield-project/
├── app.py
├── requirements.txt
├── README.md
└── Fieldnote/
    └── data/
        ├── 1w.csv
        ├── 2w.csv
        ├── 3w.csv
        └── report.xls
```

The three CSVs are NASA POWER daily weather files:
- `1w.csv` = Kolhapur
- `2w.csv` = Sangli
- `3w.csv` = Satara

`report.xls` is a separate historical crop report containing district, crop, season, and year-wise Area / Production / Yield columns. The three weather files do **not** replace this crop report.

## 2. Local test on Windows

Open Command Prompt in the folder containing `app.py`, then run:

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

## 3. GitHub upload

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Create `Fieldnote/data/`.
4. Upload all four data files into `Fieldnote/data/` with the exact filenames above.
5. Confirm the repository shows `Fieldnote/data/report.xls` (not `report.xlsx`, `Report.xls`, or a file in the root).

Do not upload `.venv/` or `__pycache__/`.

## 4. Streamlit Community Cloud

1. Sign in at https://share.streamlit.io/ using GitHub.
2. Choose **Create app**.
3. Select your repository, branch (usually `main`), and main file path `app.py`.
4. Choose **Deploy**.
5. Wait for dependencies to install and the app to start.

If deployment fails, open **Manage app → Logs** and copy the first complete red traceback.

## 5. Important data notes

- NASA POWER files must contain the standard `-END HEADER-` marker and columns `YEAR`, `DOY`, `PRECTOTCORR`, `T2M_MAX`, `T2M_MIN`, and `ALLSKY_SFC_SW_DWN`.
- The report parser supports an HTML table saved with an `.xls` extension, or a genuine Excel workbook with two header rows. The exact report layout should be tested with your actual `report.xls` before final deployment.
- The forecast uses a learned year trend plus weather features. It does not artificially add growth just to make a chart rise. If the historical trend is weak, a nearly flat forecast can be a valid result.
- Forecast intervals are empirical ranges based on out-of-year validation residuals, not a guarantee of coverage.
