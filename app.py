from pathlib import Path
import io, re, warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Fieldnote" / "data"
DISTRICT_FILES = {
    "Kolhapur": "1w.csv",
    "Sangli": "2w.csv",
    "Satara": "3w.csv",
}
DISTRICTS = list(DISTRICT_FILES)
CROPS = ["Rice", "Soyabean"]
FIRST_YEAR, LAST_YEAR = 1998, 2022
FORECAST_YEARS = list(range(2023, 2031))
LAT_TO_DISTRICT = {16.69: "Kolhapur", 16.86: "Sangli", 17.69: "Satara"}

st.set_page_config(page_title="Crop Yield Outlook", page_icon="🌾", layout="wide")

# ---------- Styling ----------
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1440px;}
.hero {padding: 1.5rem 1.7rem; border-radius: 18px; background: linear-gradient(120deg,#102b26,#1d5547); color: white; margin-bottom: 1rem;}
.hero h1 {font-size: 2.15rem; margin: 0 0 .35rem 0;}
.hero p {color:#d5e9df; margin:0; font-size:1rem;}
div[data-testid="stMetric"] {background:#f5f8f6; border:1px solid #e3ebe6; padding:14px 16px; border-radius:14px;}
section[data-testid="stSidebar"] {background:#f7faf8;}
.small-note {color:#66756d; font-size:.88rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🌾 Crop Yield Outlook</h1>
  <p>District-level yield analysis and weather-aware forecasting · Kolhapur, Sangli & Satara · Rice and Soyabean</p>
</div>
""", unsafe_allow_html=True)

FEATURE_LABELS = {
    "rain_jun": "June rainfall (mm)",
    "rain_julaug": "July–August rainfall (mm)",
    "rain_sep": "September rainfall (mm)",
    "rain_mon": "Monsoon rainfall, Jun–Sep (mm)",
    "rainy_days": "Rainy days (days)",
    "dry_spell": "Longest dry spell (days)",
    "tmax_mon": "Monsoon maximum temperature (°C)",
    "tmin_mon": "Monsoon minimum temperature (°C)",
    "solar_mon": "Monsoon solar radiation (MJ/m²/day)",
    "rain_post": "Post-monsoon rainfall, Oct–Nov (mm)",
    "tmax_post": "Post-monsoon maximum temperature (°C)",
    "tmax_pre": "Pre-monsoon maximum temperature (°C)",
}
FEATURES = list(FEATURE_LABELS)

def read_power(path):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"latitude\s+(-?\d+(?:\.\d+)?)", text, flags=re.I)
    if not match:
        raise ValueError(f"Latitude not found in NASA POWER file: {Path(path).name}")
    lat = float(match.group(1))
    if "-END HEADER-" not in text:
        raise ValueError(f"NASA POWER header marker '-END HEADER-' missing in {Path(path).name}")
    body = text.split("-END HEADER-", 1)[1].strip()
    w = pd.read_csv(io.StringIO(body))
    w.columns = [str(c).strip().upper() for c in w.columns]
    required = {"YEAR", "DOY", "PRECTOTCORR", "T2M_MAX", "T2M_MIN", "ALLSKY_SFC_SW_DWN"}
    missing = required - set(w.columns)
    if missing:
        raise ValueError(f"{Path(path).name} is missing NASA POWER columns: {', '.join(sorted(missing))}")
    for c in required:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    w = w.replace(-999, np.nan)
    w["date"] = pd.to_datetime(
        w["YEAR"].astype("Int64").astype(str) + w["DOY"].astype("Int64").astype(str).str.zfill(3),
        format="%Y%j", errors="coerce"
    )
    w = w.dropna(subset=["date"])
    return round(lat, 2), w

def max_dry_spell(values):
    best = cur = 0
    for value in values:
        if pd.isna(value):
            cur = 0
        elif value < 1:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best

def load_weather():
    frames = []
    missing_files = []
    for district, filename in DISTRICT_FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            missing_files.append(str(path.relative_to(ROOT)))
            continue
        lat, w = read_power(path)
        expected = next(k for k, v in LAT_TO_DISTRICT.items() if v == district)
        if abs(lat - expected) > 0.5:
            raise ValueError(
                f"{filename} has latitude {lat}, but it is assigned to {district} "
                f"(expected about {expected}). Check the district/file mapping."
            )
        for year in range(FIRST_YEAR, LAST_YEAR + 1):
            mon = w[(w.YEAR == year) & (w.date.dt.month.between(6, 9))]
            pre = w[(w.YEAR == year) & (w.date.dt.month.between(3, 5))]
            post = w[(w.YEAR == year) & (w.date.dt.month.between(10, 11))]
            if mon.empty:
                continue
            frames.append({
                "district": district, "year": year,
                "rain_jun": w[(w.YEAR == year) & (w.date.dt.month == 6)]["PRECTOTCORR"].sum(min_count=1),
                "rain_julaug": w[(w.YEAR == year) & (w.date.dt.month.isin([7, 8]))]["PRECTOTCORR"].sum(min_count=1),
                "rain_sep": w[(w.YEAR == year) & (w.date.dt.month == 9)]["PRECTOTCORR"].sum(min_count=1),
                "rain_mon": mon["PRECTOTCORR"].sum(min_count=1),
                "rainy_days": int((mon["PRECTOTCORR"] >= 2.5).sum()),
                "dry_spell": max_dry_spell(mon["PRECTOTCORR"].to_numpy()),
                "tmax_mon": mon["T2M_MAX"].mean(),
                "tmin_mon": mon["T2M_MIN"].mean(),
                "solar_mon": mon["ALLSKY_SFC_SW_DWN"].mean(),
                "rain_post": post["PRECTOTCORR"].sum(min_count=1),
                "tmax_post": post["T2M_MAX"].mean(),
                "tmax_pre": pre["T2M_MAX"].mean(),
            })
    if missing_files:
        raise FileNotFoundError("Missing weather file(s): " + ", ".join(missing_files))
    return pd.DataFrame(frames)

def read_crop_report(path):
    # The supplied report may be an HTML table saved with .xls extension,
    # or a real Excel workbook with two header rows.
    try:
        tables = pd.read_html(path)
        raw = max(tables, key=lambda x: x.shape[1])
    except Exception:
        raw = pd.read_excel(path, header=[0, 1])
    if raw.empty or raw.shape[1] < 5:
        raise ValueError("The crop report could not be read as a table. Please check report.xls.")
    # Normalize multi-row or flat headers into year|measure labels.
    if isinstance(raw.columns, pd.MultiIndex):
        cols = []
        for a, b in raw.columns:
            aa, bb = str(a).strip(), str(b).strip()
            cols.append(f"{aa[:4]}|{bb.split()[0]}" if aa.lower() not in ("nan", "unnamed: 0_level_0") else bb)
        raw.columns = cols
    else:
        raw.columns = [str(c).strip() for c in raw.columns]
    # First two columns in the source are location and season.
    raw = raw.copy()
    raw.columns = ["loc", "season"] + list(raw.columns[2:])
    # Find year/measure columns despite slightly different header formatting.
    col_lookup = {}
    for col in raw.columns[2:]:
        s = str(col).replace(" ", "")
        m = re.search(r"(19\d{2}|20\d{2})\|?(Area|Production|Yield)", s, re.I)
        if m:
            col_lookup[(int(m.group(1)), m.group(2).lower())] = col
    if not col_lookup:
        raise ValueError("No year/Area/Production/Yield columns found in report.xls.")
    records, crop = [], None
    for _, row in raw.iterrows():
        loc = str(row.get("loc", "")).strip()
        season = row.get("season")
        if not loc or loc.lower() == "nan" or loc.startswith(("Maharashtra", "Total")):
            continue
        if pd.isna(season) or str(season).strip().lower() == "nan":
            crop = loc.split(". ", 1)[-1].strip()
            continue
        district = loc.split(". ", 1)[-1].strip()
        for year in range(FIRST_YEAR, LAST_YEAR + 1):
            values = {}
            for measure in ("area", "production", "yield"):
                col = col_lookup.get((year, measure))
                values[measure] = pd.to_numeric(row[col], errors="coerce") if col is not None else np.nan
            records.append((crop, district, str(season).strip(), year,
                            values["area"], values["production"], values["yield"]))
    crop_df = pd.DataFrame(records, columns=[
        "crop", "district", "season", "year", "area_ha", "prod_t", "yield_tha"
    ])
    if crop_df.empty:
        raise ValueError("No crop rows were extracted from report.xls. Check its row/column layout.")
    crop_df["crop_key"] = crop_df["crop"].astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True)
    crop_df = crop_df[crop_df["crop_key"].isin(["rice", "soyabean", "soybean"])].copy()
    crop_df["crop"] = crop_df["crop_key"].map({"rice": "Rice", "soyabean": "Soyabean", "soybean": "Soyabean"})
    crop_df["district_key"] = crop_df["district"].astype(str).str.lower().str.strip()
    district_map = {d.lower(): d for d in DISTRICTS}
    crop_df["district"] = crop_df["district_key"].map(district_map)
    crop_df = crop_df.dropna(subset=["district"])
    has_total = crop_df[crop_df.season.str.lower() == "total"][["crop", "district"]].drop_duplicates()
    has_total["has_total"] = True
    crop_df = crop_df.merge(has_total, on=["crop", "district"], how="left")
    crop_df = crop_df[
        ((crop_df["has_total"] == True) & (crop_df["season"].str.lower() == "total")) |
        (crop_df["has_total"].isna() & (crop_df["season"].str.lower() == "kharif"))
    ]
    crop_df = crop_df[pd.to_numeric(crop_df["yield_tha"], errors="coerce") > 0].copy()
    crop_df["yield_kgha"] = pd.to_numeric(crop_df["yield_tha"], errors="coerce") * 1000
    return crop_df[["crop", "district", "year", "area_ha", "prod_t", "yield_tha", "yield_kgha"]]

@st.cache_data(show_spinner="Reading weather and historical crop report...")
def build_dataset():
    weather = load_weather()
    report_path = DATA_DIR / "report.xls"
    if not report_path.exists():
        raise FileNotFoundError(f"Historical crop report not found: {report_path.relative_to(ROOT)}")
    crop = read_crop_report(report_path)
    merged = crop.merge(weather, on=["district", "year"], how="inner")
    merged = merged.replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(subset=["yield_kgha"])
    for col in FEATURES:
        merged[col] = merged.groupby(["district"])[col].transform(lambda s: s.fillna(s.median()))
        merged[col] = merged[col].fillna(merged[col].median())
    merged["log_yield"] = np.log(merged["yield_kgha"])
    merged["trend"] = merged["year"] - FIRST_YEAR
    if merged.empty:
        raise ValueError("No matching crop/weather rows. Check district names and years in report.xls.")
    return merged.sort_values(["crop", "district", "year"]).reset_index(drop=True)

def make_design(frame, features):
    district_dummies = pd.get_dummies(frame["district"])
    for d in DISTRICTS:
        if d not in district_dummies:
            district_dummies[d] = 0
    district_dummies = district_dummies[DISTRICTS].astype(float)
    return pd.concat([district_dummies.reset_index(drop=True),
                      frame[["trend"]].reset_index(drop=True),
                      frame[features].reset_index(drop=True)], axis=1)

def fit_crop_models(data):
    fitted = {}
    validation_rows = []
    for crop in CROPS:
        g = data[data.crop == crop].copy().reset_index(drop=True)
        if len(g) < 12:
            raise ValueError(f"Not enough historical observations for {crop}: found {len(g)} rows.")
        X = make_design(g, FEATURES)
        y = g["log_yield"].to_numpy()
        years = g["year"].to_numpy()
        pred = np.full(len(g), np.nan)
        # Leave-one-year-out: all districts from the held-out year stay out together.
        for year in np.unique(years):
            test = years == year
            train = ~test
            if train.sum() < 6:
                continue
            model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 35)))
            model.fit(X.loc[train], y[train])
            pred[test] = np.ravel(model.predict(X.loc[test]))
        valid = np.isfinite(pred)
        if valid.sum() >= 3:
            actual = np.exp(y[valid]); predicted = np.exp(pred[valid])
            mape = np.mean(np.abs(actual - predicted) / np.maximum(actual, 1e-9)) * 100
            rmse = mean_squared_error(actual, predicted) ** 0.5
            r2 = r2_score(actual, predicted) if len(actual) > 1 else np.nan
        else:
            mape = rmse = r2 = np.nan
        validation_rows.append({"Crop": crop, "LOYO MAPE (%)": mape, "LOYO RMSE (kg/ha)": rmse, "LOYO R²": r2})
        final_model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 35)))
        final_model.fit(X, y)
        residuals = y[valid] - pred[valid] if valid.any() else y - final_model.predict(X)
        q = np.percentile(residuals, [10, 90, 2.5, 97.5])
        fitted[crop] = {"model": final_model, "columns": list(X.columns), "q": q, "history": g}
    return fitted, pd.DataFrame(validation_rows)

def forecast_one(fitted, data, district, crop, year, overrides=None):
    overrides = overrides or {}
    item = fitted[crop]
    history = item["history"]
    climate = data[(data.district == district) & (data.year.between(2013, 2022))]
    if climate.empty:
        climate = data[data.district == district]
    weather_values = climate[FEATURES].mean(numeric_only=True).to_dict()
    weather_values.update(overrides)
    row = {d: float(d == district) for d in DISTRICTS}
    row["trend"] = int(year) - FIRST_YEAR
    row.update(weather_values)
    X = pd.DataFrame([[row[c] for c in item["columns"]]], columns=item["columns"])
    mu = float(np.ravel(item["model"].predict(X))[0])
    q10, q90, q025, q975 = item["q"]
    return {
        "District": district, "Crop": crop, "Year": int(year),
        "Predicted yield (kg/ha)": float(np.exp(mu)),
        "80% lower": float(np.exp(mu + q10)), "80% upper": float(np.exp(mu + q90)),
        "95% lower": float(np.exp(mu + q025)), "95% upper": float(np.exp(mu + q975)),
    }

# ---------- Sidebar / data status ----------
with st.sidebar:
    st.header("Project data")
    st.caption("Required files in GitHub:")
    st.code("Fieldnote/data/1w.csv\nFieldnote/data/2w.csv\nFieldnote/data/3w.csv\nFieldnote/data/report.xls")
    st.caption("1w = Kolhapur · 2w = Sangli · 3w = Satara")
    st.divider()
    st.caption("Weather scenario inputs can be edited on the Forecast page.")

try:
    with st.spinner("Preparing the model..."):
        data = build_dataset()
        fitted, validation = fit_crop_models(data)
except Exception as exc:
    st.error("The model could not start because a required data file or data format needs attention.")
    st.code(str(exc))
    st.markdown("**Check the GitHub repository structure:**")
    st.code("app.py\nrequirements.txt\nFieldnote/\n  data/\n    1w.csv\n    2w.csv\n    3w.csv\n    report.xls")
    st.stop()

# ---------- Main navigation ----------
overview_tab, analysis_tab, forecast_tab, about_tab = st.tabs(
    ["Overview", "Historical analysis", "Forecast simulator", "Model & methodology"]
)

with overview_tab:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Historical records", f"{len(data):,}")
    c2.metric("Districts", f"{data.district.nunique()}")
    c3.metric("Crops", f"{data.crop.nunique()}")
    c4.metric("Years covered", f"{data.year.min()}–{data.year.max()}")
    st.subheader("Historical yield snapshot")
    summary = data.groupby(["crop", "district"])["yield_kgha"].agg(
        Observations="count", **{"Average yield (kg/ha)": "mean"},
        **{"Minimum (kg/ha)": "min"}, **{"Maximum (kg/ha)": "max"}
    ).reset_index()
    summary["Average yield (kg/ha)"] = summary["Average yield (kg/ha)"].round(0)
    summary["Minimum (kg/ha)"] = summary["Minimum (kg/ha)"].round(0)
    summary["Maximum (kg/ha)"] = summary["Maximum (kg/ha)"].round(0)
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.subheader("Model validation (leave-one-year-out)")
    st.dataframe(validation.round(2), use_container_width=True, hide_index=True)
    st.caption("Validation holds out every district observation from one year together. Metrics are calculated on out-of-year predictions.")

with analysis_tab:
    left, right = st.columns([1, 1])
    with left:
        crop_choice = st.selectbox("Select crop", CROPS, key="hist_crop")
    with right:
        district_choice = st.selectbox("Select district", ["All districts"] + DISTRICTS, key="hist_dist")
    hist = data[data.crop == crop_choice]
    if district_choice != "All districts":
        hist = hist[hist.district == district_choice]
    fig = px.line(hist, x="year", y="yield_kgha", color="district", markers=True,
                  labels={"year": "Year", "yield_kgha": "Yield (kg/ha)", "district": "District"},
                  title=f"{crop_choice}: historical yield trend")
    fig.update_layout(legend_title_text="", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Weather and yield relationship")
    corr = data[data.crop == crop_choice][FEATURES + ["yield_kgha"]].corr(numeric_only=True)[["yield_kgha"]].drop("yield_kgha")
    corr.columns = ["Correlation with yield"]
    corr = corr.sort_values("Correlation with yield")
    fig2 = px.bar(corr, x="Correlation with yield", y=corr.index, orientation="h",
                  title="Weather-feature correlation (descriptive, not causal)")
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Correlation does not establish that a weather variable caused a yield change.")

with forecast_tab:
    st.subheader("Explore a future-year scenario")
    st.write("The default scenario uses the district's 2013–2022 average weather. Turn on custom weather to test a different monsoon.")
    a, b, c = st.columns(3)
    with a:
        fd = st.selectbox("District", DISTRICTS, key="forecast_district")
    with b:
        fcrop = st.selectbox("Crop", CROPS, key="forecast_crop")
    with c:
        fyear = st.selectbox("Forecast year", FORECAST_YEARS, index=3)
    use_custom = st.toggle("Use custom weather scenario", value=False)
    overrides = {}
    climate = data[(data.district == fd) & data.year.between(2013, 2022)]
    if climate.empty:
        climate = data[data.district == fd]
    averages = climate[FEATURES].mean(numeric_only=True)
    if use_custom:
        st.markdown("**Weather inputs**")
        cols = st.columns(3)
        editable = ["rain_mon", "dry_spell", "tmax_mon", "rain_sep", "rain_julaug", "rainy_days", "solar_mon"]
        for i, key in enumerate(editable):
            lo = float(data[key].quantile(0.02))
            hi = float(data[key].quantile(0.98))
            default = float(averages[key])
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                lo, hi = default - 1, default + 1
            with cols[i % 3]:
                overrides[key] = st.slider(FEATURE_LABELS[key], min_value=float(lo), max_value=float(hi),
                                           value=float(np.clip(default, lo, hi)))
    result = forecast_one(fitted, data, fd, fcrop, fyear, overrides)
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted yield", f"{result['Predicted yield (kg/ha)']:,.0f} kg/ha")
    m2.metric("80% prediction range", f"{result['80% lower']:,.0f} – {result['80% upper']:,.0f}")
    m3.metric("95% prediction range", f"{result['95% lower']:,.0f} – {result['95% upper']:,.0f}")
    hist = data[(data.district == fd) & (data.crop == fcrop)].sort_values("year")
    forecast_rows = [forecast_one(fitted, data, fd, fcrop, yr, overrides) for yr in FORECAST_YEARS]
    future = pd.DataFrame(forecast_rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.year, y=hist.yield_kgha, mode="lines+markers", name="Historical actual"))
    fig.add_trace(go.Scatter(x=future["Year"], y=future["Predicted yield (kg/ha)"],
                             mode="lines+markers", name="Forecast"))
    fig.add_trace(go.Scatter(x=list(future["Year"]) + list(future["Year"][::-1]),
                             y=list(future["80% upper"]) + list(future["80% lower"][::-1]),
                             fill="toself", fillcolor="rgba(35,135,95,0.16)",
                             line=dict(color="rgba(255,255,255,0)"), name="80% prediction range"))
    fig.update_layout(title=f"{fcrop} yield outlook — {fd}", xaxis_title="Year",
                      yaxis_title="Yield (kg/ha)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(future.round(0), use_container_width=True, hide_index=True)
    csv = future.to_csv(index=False).encode("utf-8")
    st.download_button("Download forecast CSV", csv, file_name=f"{fd}_{fcrop}_forecast_2023_2030.csv", mime="text/csv")
    st.caption("Forecasts use the model's estimated time trend and weather relationships. They are estimates, not guaranteed outcomes; the 80%/95% ranges reflect historical out-of-year residuals.")

with about_tab:
    st.subheader("Data sources and model")
    st.markdown("""
- **Weather:** NASA POWER daily point data, summarized into seasonal district-year features.
- **Historical crop yield:** district crop report, converted from tonnes/hectare to kg/hectare.
- **Study area:** Kolhapur, Sangli and Satara.
- **Crops:** Rice and Soyabean.
- **Training period:** 1998–2022, subject to available matching records.
- **Validation:** leave-one-year-out cross-validation, keeping all districts from a year in the same test fold.
- **Model:** standardized Ridge regression with cross-validated regularization. District indicators, year trend and seasonal weather variables are predictors.
- **Forecast scenario:** 2013–2022 average weather by default, with optional user-entered weather overrides.
""")
    st.warning("A forecast should not be forced to rise or fall just to make its chart look non-flat. The time trend is learned from the historical observations; if the observed trend is weak, the scientifically honest forecast may be nearly level.")
    st.markdown("**Important:** This is an academic decision-support model. Actual yield also depends on irrigation, seed variety, soil, pests, fertilizer, policy and farm practices, which are not all represented here.")
