from __future__ import annotations
import numpy as np
import plotly.graph_objects as go
import matplotlib.colors as mcolors
import os
from datetime import datetime, timedelta
import pandas as pd
import streamlit as st
import plotly.express as px
import matplotlib.cm as cm
import requests
from bs4 import BeautifulSoup
import yfinance as yf
from datetime import datetime, date

# -----------------------------
# Page config + Styles globaux
# -----------------------------
st.set_page_config(
    page_title="Vins Benchmark - Wine Analytics",
    page_icon="🍇",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    section.main > div { max-width: 1400px; padding-top: .5rem; }
    .js-plotly-plot .plotly .legend { background-color: rgba(0,0,0,0) !important; }
    h1, h2, h3 { letter-spacing: .2px; }
    .small-muted { color: #6b7280; font-size: 0.86rem; }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Constantes et helpers visuels
# -----------------------------
DASHES = ["solid","dash","dot","dashdot","longdash","longdashdot"]
SYMBOLS = ["circle","square","diamond","x","cross","triangle-up",
           "triangle-down","star","hexagon","pentagon"]
WEEK_THRESHOLD_POINTS = 50_000  # seuil d’agrégation hebdo automatique en mode turbo



# ===== Constantes globales =====
BLUE_VINTAGES = {
    1980, 1981, 1983, 1984, 1985, 1986, 1987,
    1988, 1991, 1992, 1993, 1994, 1995, 1997,
    1998, 1999, 2001, 2002, 2004, 2006, 2007,
    2008, 2011, 2012, 2013, 2014, 2017, 2021, 2023
}

# Colormaps (globaux aussi)
yellow_cmap = mcolors.LinearSegmentedColormap.from_list(
    "yellow_gradient", ["#FFF7AE", "#FFC300", "#D4A017"]
)
red_cmap = mcolors.LinearSegmentedColormap.from_list(
    "red_gradient", ["#FFE5E5", "#FF4D4D", "#800000"]
)
blue_cmap = mcolors.LinearSegmentedColormap.from_list(
    "blue_gradient", ["#E0F7FA", "#0288D1", "#01579B"]
)

# ===== Helper couleurs / labels =====
def _to_hex(color_tuple):
    return mcolors.to_hex(color_tuple, keep_alpha=False)

def _format_tf_label(tf: pd.Timestamp, freq: str) -> str:
    tf = pd.to_datetime(tf)
    if freq == "MS":
        return tf.strftime("%Y-%m")
    if freq == "2W-MON":
        return tf.strftime("Quinzaine du %Y-%m-%d")
    return str(tf.date())

# ===== Bucket temporel (UNE seule version, réutilisée partout) =====
def timeframe_start(s: pd.Series, freq: str) -> pd.Series:
    s = pd.to_datetime(s, errors="coerce").dt.floor("D")
    if freq == "MS":
        return s.dt.to_period("M").dt.start_time
    if freq == "2W-MON":
        monday = s - pd.to_timedelta(s.dt.weekday, unit="D")
        anchor = monday.min()
        bucket = ((monday - anchor).dt.days // 14)
        return anchor + bucket * pd.Timedelta(days=14)
    # fallback: pas de regroupement => renvoie tel quel (éviter)
    return s

# ===== Fonction de tracé (globale) =====
def add_bars_to_fig_with_vintage_coloring(
    fig,
    data: pd.DataFrame,
    y_col: str,
    hover_template: str,
    title: str,
    yaxis_title: str,
    yellow_cmap,
    blue_cmap,
    timeframe_freq: str,
    use_gradient: bool = False,
    blue_vintages: set = None,   # << ajouté
):
    if blue_vintages is None:
        blue_vintages = set()
    blue_vintages = {int(v) for v in blue_vintages}  # << blindage type

    d = data.copy()
    d['millesime'] = pd.to_numeric(d['millesime'], errors='coerce').astype('Int64')
    d = d.dropna(subset=['millesime', 'tf_start', y_col])

    tf_list = sorted(d['tf_start'].unique())
    millesimes = sorted(d['millesime'].dropna().unique())

    n_tf = max(1, len(tf_list) - 1)
    def _to_hex(c): import matplotlib.colors as mcolors; return mcolors.to_hex(c, keep_alpha=False)
    def shade_for_period(tf_idx, is_blue):
        t = (tf_idx / n_tf) if (use_gradient and n_tf > 0) else 0.6
        return _to_hex(blue_cmap(t) if is_blue else yellow_cmap(t))

    for tf_idx, tf in enumerate(tf_list):
        df_tf = d[d['tf_start'] == tf].set_index('millesime')
        xs, y, colors = [], [], []
        for m in millesimes:
            xs.append(m)
            val = df_tf[y_col].get(m, np.nan)
            y.append(val)
            is_blue = (int(m) in blue_vintages)
            colors.append(shade_for_period(tf_idx, is_blue))

        fig.add_bar(
            x=xs, y=y,
            name=(pd.to_datetime(tf).strftime("%Y-%m") if timeframe_freq=="MS"
                  else pd.to_datetime(tf).strftime("Quinzaine du %Y-%m-%d")),
            marker_color=colors,
            hovertemplate=hover_template
        )

    fig.update_layout(barmode="group", title=title, xaxis_title="Millésime",
                      yaxis_title=yaxis_title, legend_title="Période", hovermode="x unified")
    return fig




def make_color_map_for_values(values: list[str]) -> dict[str, str]:
    n = max(1, len(values))
    hues = np.linspace(0, 1, n, endpoint=False)
    return dict(zip(values, [mcolors.to_hex(mcolors.hsv_to_rgb((h, 0.65, 0.85))) for h in hues]))

def colormap_to_hex_list(cmap_name: str, n: int) -> list[str]:
    cmap = cm.get_cmap(cmap_name, n)
    return [mcolors.to_hex(cmap(i)) for i in range(n)]

YELLOW_HEX_SEQ = colormap_to_hex_list("YlOrBr", 256)
BLUE_HEX_SEQ   = colormap_to_hex_list("Blues", 256)
RED_HEX_SEQ    = colormap_to_hex_list("Reds", 256)

# -----------------------------
# Caching utils
# -----------------------------
def _data_signature(df: pd.DataFrame) -> tuple:
    try:
        h1 = int(pd.util.hash_pandas_object(df.head(200), index=False).sum())
        h2 = int(pd.util.hash_pandas_object(df.tail(200), index=False).sum())
    except Exception:
        h1, h2 = 0, 0
    return (len(df), tuple(df.columns), h1, h2)

@st.cache_data(show_spinner=False)
def load_parquet(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        st.error(f"Fichier introuvable: {path}")
        st.stop()
    return pd.read_parquet(path)

# -----------------------------
# FX: Taux de change GBP -> EUR
# -----------------------------
@st.cache_data(ttl=15 * 60, show_spinner=False)
def get_conversion_rate_boursorama() -> float | None:
    try:
        url = "https://www.boursorama.com/bourse/devises/taux-de-change-livresterling-euro-GBP-EUR/"
        headers = {"User-Agent": "Mozilla/5.0"}
        r = requests.get(url, headers=headers, timeout=10)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        elts = soup.find_all("span", class_="c-instrument c-instrument--last")
        if elts:
            txt = elts[-1].text.replace(",", ".").strip()
            return float(txt)
    except Exception:
        return None
    return None

@st.cache_data(ttl=60 * 60, show_spinner=False)
def get_gbpeur_from_yahoo() -> tuple[pd.DataFrame, float | None]:
    try:
        df_fx = yf.download("GBPEUR=X", start="2024-01-01", progress=False, auto_adjust=False)
        if isinstance(df_fx, pd.DataFrame) and not df_fx.empty:
            df_fx = df_fx.reset_index()
            last_close = float(df_fx["Close"].iloc[-1])
            return df_fx, last_close
    except Exception:
        pass
    return pd.DataFrame(), None

def get_live_gbpeur_rate() -> tuple[float, str]:
    b = get_conversion_rate_boursorama()
    if b is not None and b > 0:
        return b, "Boursorama"
    _, y = get_gbpeur_from_yahoo()
    if y is not None and y > 0:
        return y, "Yahoo Finance"
    return 1.15, "Fallback"

LIVE_GBPEUR, FX_SOURCE = get_live_gbpeur_rate()

# -----------------------------
# Préprocessing & agrégations
# -----------------------------
def ensure_column(df: pd.DataFrame, name: str, default=None):
    if name not in df.columns:
        df[name] = default

@st.cache_data(show_spinner=False)
def preprocess_df(df: pd.DataFrame, sig: tuple) -> pd.DataFrame:
    """Typage homogène. Définitions:
       - price_gbp = prix_unitaire (si absent, on tente per)
       - volume = quantités (bouteilles) = per × quantite
    """
    df_ = df.copy()

    # Colonnes attendues
    for col in ["groupe","vin","millesime","format","date","negociant","prix_unitaire","per","quantite","vin_clean"]:
        ensure_column(df_, col, default=np.nan)

    # Dates
    df_["date"] = pd.to_datetime(df_["date"], errors="coerce").dt.tz_localize(None)
    df_.dropna(subset=["date"], inplace=True)
    df_["date"] = df_["date"].dt.floor("D")

    # Types
    df_["millesime"] = pd.to_numeric(df_["millesime"], errors="coerce").fillna(0).astype(int)
    for c in ["groupe","vin","format","negociant","vin_clean"]:
        df_[c] = df_[c].astype(str).str.strip()

    # Numériques
    df_["prix_unitaire"] = pd.to_numeric(df_["prix_unitaire"], errors="coerce")
    df_["per"] = pd.to_numeric(df_["per"], errors="coerce").fillna(0)
    df_["quantite"] = pd.to_numeric(df_["quantite"], errors="coerce").fillna(0)

    # Prix de référence (GBP)
    price = df_["prix_unitaire"].where(df_["prix_unitaire"].notna(), df_["per"])
    df_["price_gbp"] = pd.to_numeric(price, errors="coerce")

    # Volume = QUANTITES (bouteilles) = per × quantite
    df_["volume"] = (df_["per"] * df_["quantite"]).astype(float)

    # Catégories
    for c in ["groupe","vin","millesime","format","negociant","vin_clean"]:
        df_[c] = df_[c].astype("category")

    keep = ["format","groupe","vin","vin_clean","prix_unitaire","millesime","date","negociant","price_gbp","quantite","volume","per"]
    df_ = df_[keep].sort_values(["vin","millesime","format","date","negociant"]).reset_index(drop=True)
    return df_

@st.cache_data(show_spinner=False)
def aggregate_daily_by_negociant(df_prep: pd.DataFrame, sig: tuple) -> pd.DataFrame:
    """Agrégat quotidien par négociant (PAS de ffill ici)."""
    keys = ["format","groupe","vin","vin_clean","millesime","negociant","date"]
    agg = (
        df_prep
        .groupby(keys, observed=True)
        .agg(prix_min=("price_gbp","min"),
             volume=("volume","sum"))                # volume = quantités
        .reset_index()
    )
    return agg

# -----------------------------
# Ffill journalier utilitaire
# -----------------------------
from pandas.api.types import is_categorical_dtype

def pad_and_ffill_daily(
    df: pd.DataFrame,
    group_cols=("groupe","vin","millesime","negociant"),
    date_col="date",
    value_cols=("prix_min","volume"),
    limit_days: int | None = 0,
    bfill_at_start: bool = False
) -> pd.DataFrame:
    if df.empty:
        return df

    cats = {c: df[c].dtype for c in group_cols if c in df.columns and is_categorical_dtype(df[c].dtype)}
    lim = None if not limit_days else int(limit_days)
    out = []

    for _, g in df.groupby(list(group_cols), observed=True, sort=False):
        g = g.sort_values(date_col)
        start, end = g[date_col].min(), g[date_col].max()
        idx = pd.date_range(start, end, freq="D")

        g2 = g.set_index(date_col).reindex(idx)
        g2.index.name = date_col

        for c in group_cols:
            g2[c] = g[c].iloc[0]

        for v in value_cols:
            if v in g2.columns:
                g2[v] = g2[v].ffill(limit=lim)
                if bfill_at_start:
                    g2[v] = g2[v].bfill(limit=lim)

        out.append(g2.reset_index())

    out = pd.concat(out, ignore_index=True)
    for c, dt in cats.items():
        out[c] = out[c].astype(dt)

    keep = [*group_cols, date_col, *[v for v in value_cols if v in out.columns]]
    out = out[keep].sort_values([*group_cols, date_col]).reset_index(drop=True)
    return out

# -----------------------------
# Compactage temporel (perf)
# -----------------------------
def maybe_compact(df: pd.DataFrame, value_col: str, how: str, turbo: bool) -> pd.DataFrame:
    if not turbo or df.empty or len(df) <= WEEK_THRESHOLD_POINTS:
        return df
    x = df.copy()
    x["date"] = pd.to_datetime(x["date"]).dt.to_period("W").dt.start_time
    agg = "min" if how == "min" else "sum"
    x = (
        x.groupby(["vin","millesime","date"], observed=True)[value_col]
        .agg(agg).reset_index()
    )
    return x

# -----------------------------
# Helpers graphiques
# -----------------------------
def legend_style_right():
    return dict(
        orientation="v",
        x=1.02, xanchor="left",
        y=0.5,  yanchor="middle",
        bgcolor="rgba(0,0,0,0)",
        bordercolor="rgba(0,0,0,0)",
        title_text=""
    )

def colors_by_vintage_and_timeframes(df: pd.DataFrame, blue_vintages: set[int]) -> dict[tuple[int, pd.Timestamp], str]:
    """Retourne une couleur par (millesime, timeframe_start_date),
       avec dégradé Bleu pour millésimes bleus et Jaune sinon.
    """
    out = {}
    # Pour chaque millésime, on prend son propre cmap et on étale la palette sur ses timeframes ordonnés
    for mil, g in df.groupby("millesime", observed=True):
        g = g.sort_values("date")
        tf_unique = g["date"].unique().tolist()
        n = max(1, len(tf_unique))
        base_seq = BLUE_HEX_SEQ if int(mil) in blue_vintages else YELLOW_HEX_SEQ
        for i, tf in enumerate(tf_unique):
            color = base_seq[int(i * (len(base_seq) - 1) / max(1, n - 1))] if n > 1 else base_seq[len(base_seq)//2]
            out[(int(mil), pd.to_datetime(tf))] = color
    return out

def add_bars_timeframe_vintage_colors(
    fig: go.Figure,
    df: pd.DataFrame,      # colonnes: millesime, date (tf_start), y_col
    y_col: str,
    blue_vintages: set[int],
    title: str,
    yaxis_title: str,
    hover_template: str
) -> go.Figure:
    if df.empty:
        fig.update_layout(title=title)
        return fig

    # Couleurs par (millesime, timeframe)
    colormap = colors_by_vintage_and_timeframes(df, blue_vintages)

    # Barres (une barre par millésime et timeframe)
    for _, row in df.sort_values(["millesime","date"]).iterrows():
        mil = int(row["millesime"])
        tf  = pd.to_datetime(row["date"])
        fig.add_trace(go.Bar(
            x=[tf],
            y=[row[y_col]],
            marker=dict(color=colormap[(mil, tf)]),
            showlegend=False,
            hovertemplate=hover_template
        ))

    # Légende synthétique des timeframes (couleurs prises depuis le millésime le plus élevé)
    tf_unique_sorted = sorted(df["date"].unique())
    # On choisit un millésime pivot pour fixer les couleurs des timeframes en légende (le plus récent)
    if not df["millesime"].empty:
        pivot_mil = int(sorted(df["millesime"].unique())[-1])
        for tf in tf_unique_sorted:
            c = colormap.get((pivot_mil, pd.to_datetime(tf)))
            if c is None:  # fallback si pivot_mil n'a pas ce timeframe
                # cherche le premier disponible
                for mil in sorted(df["millesime"].unique(), reverse=True):
                    c = colormap.get((int(mil), pd.to_datetime(tf)))
                    if c: break
            fig.add_trace(go.Scatter(
                x=[None], y=[None],
                mode="lines+markers",
                marker=dict(size=10, color=c or "#999"),
                legendgroup=str(pd.to_datetime(tf).date()),
                showlegend=True,
                name=str(pd.to_datetime(tf).date())
            ))

    fig.update_layout(
        title=title,
        xaxis_title="Début de période",
        yaxis_title=yaxis_title,
        template="plotly_white",
        hovermode="x unified",
        height=380,
        legend=legend_style_right(),
        margin=dict(l=50, r=220, t=60, b=40)
    )
    return fig

# -----------------------------
# Données
# -----------------------------
RAW_PATH = "sub_df.parquet"
df_raw = load_parquet(RAW_PATH)
sig = _data_signature(df_raw)
df_prep = preprocess_df(df_raw, sig)
df_neg_daily = aggregate_daily_by_negociant(df_prep, sig)

# Listes pour UI
formats_all = sorted([x for x in df_prep["format"].cat.categories.tolist() if x])
groupes_all = sorted([x for x in df_prep["groupe"].cat.categories.tolist() if x])
millesimes_all = sorted([int(x) for x in df_prep["millesime"].cat.categories.tolist() if pd.notna(x)])
vin_clean_all = sorted([x for x in df_prep["vin_clean"].cat.categories.tolist() if x])

default_format_index = formats_all.index("75cl") if "75cl" in formats_all else 0
default_groupes = ["Premiers"] if "Premiers" in groupes_all else (groupes_all[:1] if groupes_all else [])
default_millesimes = [str(millesimes_all[-9])] if millesimes_all else []

# -----------------------------
# Sidebar: Navigation + options globales
# -----------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Sélection page :",
    ("Analyse Groupes/Benchmarks", "Analyse Château - Prix & Volume", "Analyse Vin - Prix & Volume")
)

st.sidebar.markdown("---")
st.sidebar.title("Paramètres")
use_webgl = st.sidebar.checkbox("Accélération WebGL", value=True, help="Scattergl pour des tracés plus rapides.")
turbo = st.sidebar.checkbox("Mode turbo (agrège si très dense)", value=True, help="Agrège à la semaine si beaucoup de points.")
propager_volume = st.sidebar.checkbox("Propager les quantités pendant ffill", value=True, help="Sinon, quantités=0 sur les jours insérés.")
# Choix des millésimes bleus (pour les dégradés bleus vs jaunes)

st.sidebar.caption(f"Taux GBP→EUR actuel: {LIVE_GBPEUR:.4f} ({FX_SOURCE})")
Trace = go.Scattergl if use_webgl else go.Scatter

# ======================================================================================
# Page 1: Analyse Groupes / Benchmarks
# ======================================================================================
if page == "Analyse Groupes/Benchmarks":
    st.header("Analyse Groupes / Benchmarks")

    with st.form("bench_filters"):
        c1, c2, c3 = st.columns([1, 1.2, 1.4])
        with c1:
            fmt_sel = st.selectbox("Format", formats_all, index=min(default_format_index, len(formats_all)-1))
        with c2:
            groupes_sel = st.multiselect("Groupes (max 3)", options=groupes_all, default=default_groupes, max_selections=3)
        with c3:
            millesimes_sel = st.multiselect("Millésimes (max 10)", options=[str(m) for m in millesimes_all],
                                            default=default_millesimes, max_selections=10)

        c4, c5 = st.columns([1,1])
        with c4:
            min_d, max_d = df_prep["date"].min(), df_prep["date"].max()
            date_debut = st.date_input("Date début", min_d.date() if not pd.isna(min_d) else datetime.today().date())
        with c5:
            date_fin = st.date_input("Date fin", max_d.date() if not pd.isna(max_d) else datetime.today().date())

        submitted = st.form_submit_button("Mettre à jour")

    if not submitted and "bench_once" not in st.session_state:
        st.stop()
    st.session_state["bench_once"] = True

    if len(groupes_sel) == 0 or len(millesimes_sel) == 0:
        st.info("Sélectionnez au moins un groupe et un millésime.")
        st.stop()

    plot_start = pd.to_datetime(date_debut)
    plot_end   = pd.to_datetime(date_fin)
    mil_int = [int(m) for m in millesimes_sel]

    # Filtre rapide (déjà agrégé jour/négociant)
    filt = (
        (df_neg_daily["format"] == fmt_sel) &
        (df_neg_daily["groupe"].isin(groupes_sel)) &
        (df_neg_daily["millesime"].isin(mil_int)) &
        (df_neg_daily["date"].between(plot_start, plot_end))
    )
    data = df_neg_daily.loc[filt].copy()

    if data.empty:
        st.info("Aucune donnée pour ces critères.")
        st.stop()

    # Ffill par négociant
    NEG_COL = "negociant"
    ffill_cols = ["prix_min", "volume"] if propager_volume else ["prix_min"]
    data_ff = pad_and_ffill_daily(
        data,
        group_cols=("groupe","vin","millesime", NEG_COL),
        date_col="date",
        value_cols=tuple(ffill_cols),
        limit_days=0,
        bfill_at_start=False
    )
    if not propager_volume:
        data_ff["volume"] = data_ff["volume"].fillna(0.0)

    # Agrégats inter-négociants -> niveau VIN/JOUR
    prix_vin = (
        data_ff
        .groupby(["vin","millesime","date"], observed=True)["prix_min"]
        .min()
        .reset_index()
    )
    vol_vin = (
        data_ff
        .groupby(["vin","millesime","date"], observed=True)["volume"]
        .sum(min_count=1)
        .reset_index()
    )

    # Compactage (perf)
    prix_vin = maybe_compact(prix_vin, "prix_min", how="min", turbo=turbo)
    vol_vin  = maybe_compact(vol_vin,  "volume",  how="sum", turbo=turbo)

    # Styles
    vins_unique = sorted(prix_vin["vin"].unique().tolist())
    color_map = make_color_map_for_values(vins_unique)
    mil_sorted = sorted(prix_vin["millesime"].unique().tolist())
    dash_map = {m: DASHES[i % len(DASHES)] for i, m in enumerate(mil_sorted)}
    symb_map = {m: SYMBOLS[i % len(SYMBOLS)] for i, m in enumerate(mil_sorted)}

    # Graphique PRIX
    fig_prix = go.Figure()
    for (vin, mil), s in prix_vin.groupby(["vin","millesime"], observed=True):
        s = s.sort_values("date")
        if s.empty: continue
        legend_key = f"{vin} — {mil}"
        fig_prix.add_trace(
            Trace(
                x=s["date"], y=s["prix_min"],
                mode="lines+markers",
                name=legend_key,
                legendgroup=legend_key,
                line=dict(color=color_map.get(vin, "#444"), width=2, dash=dash_map.get(mil, "solid")),
                marker=dict(size=6, symbol=symb_map.get(mil, "circle"), color=color_map.get(vin, "#444")),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Prix min (GBP): £%{y:.2f}"
                              "<br>Vin: "+ str(vin) +"<br>Millésime: "+ str(mil) +"<extra></extra>"
            )
        )
    fig_prix.update_layout(
        title=f"Meilleur prix observé (min/jour) — format {fmt_sel}",
        xaxis_title="Date",
        yaxis_title="Prix unitaire (GBP)",
        template="plotly_white",
        hovermode="x unified",
        height=440,
        legend=legend_style_right(),
        margin=dict(l=50, r=220, t=60, b=40)
    )
    st.plotly_chart(fig_prix, use_container_width=True)

    # Graphique QUANTITÉS (bouteilles)
    fig_vol = go.Figure()
    for (vin, mil), s in vol_vin.groupby(["vin","millesime"], observed=True):
        s = s.sort_values("date")
        if s.empty: continue
        legend_key = f"{vin} — {mil}"
        fig_vol.add_trace(
            Trace(
                x=s["date"], y=s["volume"],
                mode="lines+markers",
                name=legend_key,
                legendgroup=legend_key,
                line=dict(color=color_map.get(vin, "#444"), width=2, dash=dash_map.get(mil, "solid")),
                marker=dict(size=5, symbol=symb_map.get(mil, "circle"), color=color_map.get(vin, "#444")),
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Quantités: %{y:.0f} btles"
                              "<br>Vin: "+ str(vin) +"<br>Millésime: "+ str(mil) +"<extra></extra>"
            )
        )
    fig_vol.update_layout(
        title=f"Quantités disponibles — format {fmt_sel}",
        xaxis_title="Date",
        yaxis_title="Quantités (bouteilles)",
        template="plotly_white",
        hovermode="x unified",
        height=360,
        legend=legend_style_right(),
        margin=dict(l=50, r=220, t=60, b=40)
    )
    st.plotly_chart(fig_vol, use_container_width=True)



# --- Compat menu vins (évite NameError et garde les jolis noms si déjà définis)
vin_options = sorted(df_raw['vin_clean'].dropna().unique().tolist())
if len(vin_options) == 0:
    st.warning("Aucun vin dans df['vin_clean'].")
    st.stop()

try:
    vin_display_names  # déjà défini ailleurs ?
    # on ne garde que les vins présents et on complète les manquants en identitaire
    vin_display_names = {k: v for k, v in vin_display_names.items() if k in vin_options}
    for v in vin_options:
        vin_display_names.setdefault(v, v)
except NameError:
    # pas défini: mapping identitaire vin_clean -> même libellé
    vin_display_names = {v: v for v in vin_options}

display_wine_options = [vin_display_names[v] for v in vin_options]

# ======================================================================================
# Page 2: Analyse Château - Prix & Volume (2 graphiques, Jaune/Bleu par millésime)
# ======================================================================================
# =========================
# FIX FONCTIONS DE PLOT
# =========================
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib import colors as mcolors


def _timeframe_end(start_date: pd.Timestamp, timeframe_freq: str) -> pd.Timestamp:
    if timeframe_freq == "7D":
        return start_date + pd.Timedelta(days=6)
    elif timeframe_freq == "14D":
        return start_date + pd.Timedelta(days=13)
    elif timeframe_freq == "30D":
        return start_date + pd.Timedelta(days=29)
    return start_date

def add_bars_to_fig_with_vintage_coloring(fig, data, y_col, hover_template, title, yaxis_title, yellow_cmap, blue_cmap, timeframe_freq):
    """
    data: colonnes attendues -> ['millesime', 'date', y_col]
    'date' = début de la période (timeframe_start_date)
    """
    # Vintages "bleus" (on garde ta liste)
    vintage_colors = {
        1980:'blue',1981:'blue',1983:'blue',1984:'blue',1985:'blue',1986:'blue',1987:'blue',
        1988:'blue',1991:'blue',1992:'blue',1993:'blue',1994:'blue',1995:'blue',1997:'blue',
        1998:'blue',1999:'blue',2001:'blue',2002:'blue',2004:'blue',2006:'blue',2007:'blue',
        2008:'blue',2011:'blue',2012:'blue',2013:'blue',2014:'blue',2017:'blue',2021:'blue',
        2023:'blue'
    }

    data = data.copy()
    data = data.sort_values(['millesime', 'date']).reset_index(drop=True)

    unique_timeframes = {}  # label -> color
    x_position = 0
    centered_x_vals = []
    vintage_labels = []

    for vintage, group in data.groupby('millesime', observed=True):
        group = group.sort_values('date')
        num_timeframes = len(group)
        x_values = [x_position + i for i in range(num_timeframes)]
        y_values = group[y_col].tolist()

        # Choix du cmap selon vintage
        cmap = blue_cmap if int(vintage) in vintage_colors else yellow_cmap
        if num_timeframes > 1:
            colors = [mcolors.to_hex(cmap(i / (num_timeframes - 1))) for i in range(num_timeframes)]
        else:
            colors = [mcolors.to_hex(cmap(0.5))]

        # Légende des timeframes (une seule entrée par label)
        for i, row in enumerate(group.itertuples(index=False)):
            start_date = pd.to_datetime(getattr(row, 'date'))
            end_date = _timeframe_end(start_date, timeframe_freq)
            label = f"{start_date.date()} - {end_date.date()}"
            if label not in unique_timeframes:
                unique_timeframes[label] = colors[i if i < len(colors) else -1]

        # Ajout des barres
        fig.add_trace(go.Bar(
            x=x_values,
            y=y_values,
            marker=dict(color=colors),
            showlegend=False,
            hovertemplate=hover_template
        ))

        centered_x_vals.append(np.mean(x_values) if len(x_values) else x_position)
        vintage_labels.append(int(vintage))
        x_position += num_timeframes + 2  # espacement entre millésimes

    # Axes + layout
    fig.update_layout(
        title=title,
        xaxis=dict(
            title="Millésime",
            tickvals=centered_x_vals,
            ticktext=vintage_labels,
            tickangle=-45,
            rangeslider=dict(visible=True),
        ),
        yaxis=dict(title=yaxis_title, automargin=True, autorange=True, fixedrange=False),
        barmode='group'
    )

    # Légende des périodes (points invisibles colorés)
    for label, color in unique_timeframes.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(size=10, color=color),
            legendgroup=label,
            showlegend=True,
            name=label
        ))

    return fig

def add_bars_to_fig_simple(fig, data, y_col, hover_template, title, yaxis_title, red_cmap, timeframe_freq):
    """
    data: colonnes attendues -> ['millesime', 'date', y_col]
    'date' = début de la période (timeframe_start_date)
    """
    data = data.copy()
    data = data.sort_values(['millesime', 'date']).reset_index(drop=True)

    unique_timeframes = {}
    x_position = 0
    centered_x_vals = []
    vintage_labels = []

    for vintage, group in data.groupby('millesime', observed=True):
        group = group.sort_values('date')
        num_timeframes = len(group)
        x_values = [x_position + i for i in range(num_timeframes)]
        y_values = group[y_col].tolist()

        if num_timeframes > 1:
            colors = [mcolors.to_hex(red_cmap(i / (num_timeframes - 1))) for i in range(num_timeframes)]
        else:
            colors = [mcolors.to_hex(red_cmap(0.5))]

        # Légende des timeframes
        for i, row in enumerate(group.itertuples(index=False)):
            start_date = pd.to_datetime(getattr(row, 'date'))
            end_date = _timeframe_end(start_date, timeframe_freq)
            label = f"{start_date.date()} - {end_date.date()}"
            if label not in unique_timeframes:
                unique_timeframes[label] = colors[i if i < len(colors) else -1]

        fig.add_trace(go.Bar(
            x=x_values,
            y=y_values,
            marker=dict(color=colors),
            showlegend=False,
            hovertemplate=hover_template
        ))

        centered_x_vals.append(np.mean(x_values) if len(x_values) else x_position)
        vintage_labels.append(int(vintage))
        x_position += num_timeframes + 2

    fig.update_layout(
        title=title,
        xaxis=dict(
            title="Millésime",
            tickvals=centered_x_vals,
            ticktext=vintage_labels,
            tickangle=-45,
            rangeslider=dict(visible=True),
        ),
        yaxis=dict(title=yaxis_title, automargin=True, autorange=True, fixedrange=False),
        barmode='group'
    )

    for label, color in unique_timeframes.items():
        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode="markers",
            marker=dict(size=10, color=color),
            legendgroup=label,
            showlegend=True,
            name=label
        ))

    return fig


# =========================
# HELPERS BUCKETING + MENU
# =========================
def assign_timeframe_start_date(dates: pd.Series, freq: str) -> pd.Series:
    dates = pd.to_datetime(dates, errors='coerce').dt.floor('D')
    if freq == '7D':
        # Semaine calée sur lundi
        return dates - pd.to_timedelta(dates.dt.weekday, unit='D')
    elif freq == '14D':
        # Quinzaine calée sur lundi (ancre = plus ancien lundi présent)
        monday = dates - pd.to_timedelta(dates.dt.weekday, unit='D')
        anchor = monday.min()
        bucket = ((monday - anchor).dt.days // 14)
        return anchor + bucket * pd.Timedelta(days=14)
    elif freq == '30D':
        # Début de mois calendrier
        return dates.dt.to_period('M').dt.start_time
    else:
        return dates

# =========================
# PAGE: Analyse Château - Prix & Volume
# =========================
if page == "Analyse Château - Prix & Volume":

    # --- Menu vins (anti-NameError, conserve jolis libellés si déjà fournis)
    vin_options = sorted(df_raw['vin_clean'].dropna().unique().tolist())
    if len(vin_options) == 0:
        st.error("Aucun vin disponible dans df['vin_clean'].")
        st.stop()


    display_wine_options = [vin_display_names[v] for v in vin_options]

    selected_display_name = st.sidebar.selectbox("Choisir un vin", display_wine_options)
    selected_wine = next(key for key, value in vin_display_names.items() if value == selected_display_name)

    # Formats
    format_options = {vin: df_prep[df_prep['vin_clean'] == vin]['format'].dropna().unique() for vin in vin_options}
    selected_format = st.sidebar.selectbox("Choisir un format", format_options[selected_wine])

    # Timeframes
    timeframe_options = {"1 Semaine": "7D", "2 Semaines": "14D", "1 Mois": "30D"}
    selected_timeframe = st.sidebar.selectbox("Choisir un *timeframe*", list(timeframe_options.keys()), index=1)
    timeframe_freq = timeframe_options[selected_timeframe]

    st.title("Analyse Château - Prix & Volume")

    # =========================
    # Données filtrées
    # =========================
    filtered_df = df_prep[(df_prep['vin_clean'] == selected_wine) & (df_prep['format'] == selected_format)].copy()
    if filtered_df.empty:
        st.info("Pas de données pour ces filtres.")
        st.stop()

    # Vérifs colonnes minimales
    required_cols = {'date','millesime','per','quantite','prix_unitaire'}
    missing = [c for c in required_cols if c not in filtered_df.columns]
    if missing:
        st.error(f"Colonnes manquantes: {missing}")
        st.stop()

    # Typages + colonnes de travail
    filtered_df['date'] = pd.to_datetime(filtered_df['date'], errors='coerce').dt.floor('D')
    filtered_df['millesime'] = pd.to_numeric(filtered_df['millesime'], errors='coerce').astype('Int64')
    filtered_df = filtered_df.dropna(subset=['date','millesime'])
    filtered_df['total_quantity_available'] = pd.to_numeric(filtered_df['per'], errors='coerce') * pd.to_numeric(filtered_df['quantite'], errors='coerce')

    # Conversion EUR (fallback = 1.0 si non fourni)
    try:
        conversion_rate
    except NameError:
        conversion_rate = 1.0
    filtered_df['prix_eur_equiv'] = pd.to_numeric(filtered_df['prix_unitaire'], errors='coerce') * float(conversion_rate)

    # =========================
    # PRIX = MIN d'un seul jour par période
    # =========================
    daily_min_price = (
        filtered_df.groupby(['millesime', 'date'], observed=True)['prix_eur_equiv']
        .min().reset_index(name='min_price_day')
    )
    daily_min_price['timeframe_start_date'] = assign_timeframe_start_date(daily_min_price['date'], timeframe_freq)
    idx_min = daily_min_price.groupby(['millesime','timeframe_start_date'], observed=True)['min_price_day'].idxmin()

    price_tf = (
        daily_min_price.loc[idx_min, ['millesime', 'timeframe_start_date', 'min_price_day']]
        .rename(columns={'timeframe_start_date': 'date', 'min_price_day': 'prix_eur_equiv'})
        .sort_values(['millesime','date'])
        .reset_index(drop=True)
    )

    # =========================
    # VOLUMES = MAX d'un seul jour (somme inter-négociants) par période
    # =========================
    grouped_volumes = (
        filtered_df.groupby(['millesime','date'], observed=True)['total_quantity_available']
        .sum().reset_index(name='qty_day')
    )
    grouped_volumes['timeframe_start_date'] = assign_timeframe_start_date(grouped_volumes['date'], timeframe_freq)
    idx_max = grouped_volumes.groupby(['millesime','timeframe_start_date'], observed=True)['qty_day'].idxmax()

    qty_tf = (
        grouped_volumes.loc[idx_max, ['millesime','timeframe_start_date','qty_day']]
        .rename(columns={'timeframe_start_date':'date','qty_day':'total_quantity_available'})
        .sort_values(['millesime','date'])
        .reset_index(drop=True)
    )


    # =========================
    # PLOTS
    # =========================
    # Prix
    fig_price = go.Figure()
    fig_price = add_bars_to_fig_with_vintage_coloring(
        fig_price,
        price_tf,
        'prix_eur_equiv',
        "Prix - EUR: %{y}<extra></extra>",
        f"Meilleure offre par {selected_timeframe} pour {selected_display_name} - {selected_format}",
        "Meilleure Offre (EUR - €)",
        yellow_cmap,
        blue_cmap,
        timeframe_freq
    )
    fig_price.update_layout(yaxis=dict(autorange=True, fixedrange=False))
    st.plotly_chart(fig_price, use_container_width=True)

    # Volumes
    fig_quantity = go.Figure()
    fig_quantity = add_bars_to_fig_simple(
        fig_quantity,
        qty_tf,
        'total_quantity_available',
        "Volumes visibles : %{y}<extra></extra>",
        f"Volumes visibles par {selected_timeframe} pour {selected_display_name} - {selected_format}",
        "Total Volume Visible (btles)",
        red_cmap,
        timeframe_freq
    )
    fig_quantity.update_layout(
        yaxis=dict(autorange=True, fixedrange=False),
        xaxis_title="Début du Timeframe",
        yaxis_title="Total Quantity Available",
        title=f"Volumes visibles par {selected_timeframe} pour {selected_display_name} - {selected_format}"
    )
    st.plotly_chart(fig_quantity, use_container_width=True)



# ======================================================================================
# Page 3: Analyse Vin - Prix & Volume (détail négociants + hover ventilé)
# ======================================================================================
# --- paramètres généraux (en haut du fichier si tu veux) ---


elif page == "Analyse Vin - Prix & Volume":
    st.header("Analyse Vin - Prix & Volume")

    PREFERRED_FORMAT = "75cl"

    # --- mapping vins affichés <-> vin_clean ---
    def get_longest_vin(series: pd.Series) -> str:
        vals = [str(v) for v in series.dropna().unique()]
        return max(vals, key=len) if vals else ""

    def keep_or_default(value, options, preferred=None):
        if options is None: options = []
        if value in options: return value
        if preferred in options: return preferred
        return options[0] if options else None

    def idx(options, value):
        try:
            return options.index(value)
        except Exception:
            return 0


    vin_clean_to_vin = (
        df_prep.groupby("vin_clean")["vin"].apply(get_longest_vin).to_dict()
    )
    vin_display_to_clean = {v: k for k, v in vin_clean_to_vin.items()}
    display_wine_options = [vin_clean_to_vin[v] for v in vin_clean_all]

    # --- bornes de dates ---
    last_date_in_data = df_prep["date"].max()
    min_date = df_prep["date"].min().date() if not df_prep["date"].empty else datetime(2020,1,1).date()
    max_date = last_date_in_data.date() if pd.notna(last_date_in_data) else datetime.today().date()

    # --- état persistant (NE PAS utiliser ces clés comme keys de widgets) ---
    ss = st.session_state
    if "ss_vin_display" not in ss:
        ss.ss_vin_display = display_wine_options[0] if display_wine_options else ""
    # synchroniser vin avec les options actuelles
    ss.ss_vin_display = keep_or_default(ss.ss_vin_display, display_wine_options)

    vin_selected_display = ss.ss_vin_display
    vin_selected_clean = vin_display_to_clean.get(vin_selected_display)

    mil_sorted = sorted(
        df_prep.loc[df_prep["vin_clean"] == vin_selected_clean, "millesime"]
        .dropna().unique().tolist(),
        reverse=True
    )
    if "ss_millesime" not in ss:
        ss.ss_millesime = mil_sorted[0] if mil_sorted else None
    ss.ss_millesime = keep_or_default(ss.ss_millesime, mil_sorted, preferred=mil_sorted[0] if mil_sorted else None)

    format_options = sorted(
        df_prep.loc[
            (df_prep["vin_clean"] == vin_selected_clean) &
            (df_prep["millesime"] == ss.ss_millesime),
            "format"
        ].dropna().unique().tolist()
    )
    if "ss_format" not in ss:
        ss.ss_format = keep_or_default(None, format_options, preferred=PREFERRED_FORMAT)
    ss.ss_format = keep_or_default(ss.ss_format, format_options, preferred=PREFERRED_FORMAT)

    if "ss_date" not in ss:
        ss.ss_date = max_date
    ss.ss_date = min(max(ss.ss_date, min_date), max_date)

    # --- FORMULAIRE (AUCUNE key passée aux widgets) ---
    with st.form("vin_filters"):
        col1, col2, col3, col4 = st.columns([1.6, 1, 1, 1.2])

        with col1:
            vin_selected_display_w = st.selectbox(
                "Choisissez un vin",
                display_wine_options,
                index=idx(display_wine_options, ss.ss_vin_display),
            )
        with col2:
            # NB: mil_sorted est basé sur ss.ss_vin_display (valeur persistée)
            millesime_selected_w = st.selectbox(
                "Choisissez un millésime",
                mil_sorted,
                index=idx(mil_sorted, ss.ss_millesime),
            )
        with col3:
            # NB: format_options est basé sur (vin, millésime) persistés
            format_selected_w = st.selectbox(
                "Choisissez un format",
                format_options,
                index=idx(format_options, ss.ss_format),
            )
        with col4:
            date_selected_w = st.date_input(
                "Choisissez une date",
                value=ss.ss_date,
                min_value=min_date,
                max_value=max_date,
            )

        submitted = st.form_submit_button("Mettre à jour")

    # --- Mise à jour de l'état persistant à la soumission, puis relance propre ---
    if submitted:
        ss.ss_vin_display = vin_selected_display_w
        ss.ss_millesime = millesime_selected_w
        ss.ss_format = format_selected_w
        ss.ss_date = date_selected_w
        st.rerun()  # garantit que les options dépendantes se recalculent

    # --- valeurs finales à utiliser pour les filtres ---
    vin_selected_clean = vin_display_to_clean.get(ss.ss_vin_display)
    millesime_selected = ss.ss_millesime
    format_selected = ss.ss_format
    date_selected = ss.ss_date

    base = df_neg_daily.loc[
        (df_neg_daily["vin_clean"] == vin_selected_clean) &
        (df_neg_daily["millesime"] == millesime_selected) &
        (df_neg_daily["format"] == format_selected)
    ].copy()

    if base.empty:
        st.info("Aucune donnée pour ces critères.")
        st.stop()


    # Ffill par négociant
    base_ff = pad_and_ffill_daily(
        base, group_cols=("groupe","vin","millesime","negociant"),
        date_col="date", value_cols=("prix_min","volume"),
        limit_days=0, bfill_at_start=False
    )

    # Stats jour-level
    day_min_price = (
        base_ff.groupby(["date"], observed=True)["prix_min"]
        .min().rename("prix_unitaire").reset_index()
    )
    day_qty = (
        base_ff.groupby(["date"], observed=True)["volume"]   # volume = quantités
        .sum().rename("quantites").reset_index()
    )
    df_stats = day_min_price.merge(day_qty, on="date", how="outer").sort_values("date")
    df_stats["prix_eur_equiv"] = df_stats["prix_unitaire"] * LIVE_GBPEUR

    # Hover par point: ventilation des stocks par négociant
    # On agrège par date & négociant pour récupérer la décomposition
    neg_qty_by_day = (
        base_ff.groupby(["date","negociant"], observed=True)["volume"]
        .sum().reset_index()
        .sort_values(["date","volume"], ascending=[True, False])
    )
    # Construit un texte HTML pour chaque date
    def build_hover(group: pd.DataFrame) -> str:
        date = pd.to_datetime(group["date"].iloc[0])
        total = float(group["volume"].sum())
        lines = [f"<b>Date:</b> {date:%Y-%m-%d}<br><b>Quantités totales:</b> {total:.0f} btles<br><br><b>Détail par négociant:</b>"]
        for _, r in group.iterrows():
            lines.append(f"{r['negociant']}: {float(r['volume']):.0f}")
        return "<br>".join(lines)

    hover_map = {
        d: build_hover(g) for d, g in neg_qty_by_day.groupby("date", observed=True)
    }
    # Aligne le hover_text sur df_stats (une entrée par date)
    df_stats["hover_text"] = df_stats["date"].map(hover_map).fillna(
        df_stats["date"].dt.strftime("<b>Date:</b> %Y-%m-%d<br>(pas de détail négociant)")
    )

    # Sélection de date: on accroche au plus proche si nécessaire
    sel_date = pd.to_datetime(date_selected)
    if sel_date not in base_ff["date"].unique():
        nearest_idx = (base_ff["date"] - sel_date).abs().idxmin()
        sel_date = pd.to_datetime(base_ff.loc[nearest_idx, "date"])

    # Détail négociants le jour sélectionné
    df_stock = (
        base_ff.loc[base_ff["date"] == sel_date, ["negociant","prix_min","volume"]]
        .rename(columns={"prix_min":"prix_unitaire","volume":"quantites"})
        .dropna(subset=["prix_unitaire"])
        .sort_values("prix_unitaire")
        .reset_index(drop=True)
    )
    if not df_stock.empty:
        df_stock["prix_eur_equiv"] = df_stock["prix_unitaire"] * LIVE_GBPEUR
        df_stock["quantites"] = df_stock["quantites"].fillna(0).astype(float)

    # Mise en page
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader(f"Évolution de la meilleure offre — {vin_selected_display} — {millesime_selected} — {format_selected}")

        fig_price = go.Figure()
        fig_price.add_trace(
            Trace(
                x=df_stats["date"], y=df_stats["prix_unitaire"],
                mode="lines+markers",
                name="Prix Min GBP",
                line=dict(color='#b8860b'),
                hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Prix Min GBP:</b> £%{y:.2f}<extra></extra>"
            )
        )
        fig_price.add_trace(
            Trace(
                x=df_stats["date"], y=df_stats["prix_eur_equiv"],
                mode="lines+markers",
                name="Prix Min EUR",
                line=dict(color='#2b8cbe'),
                hovertemplate="<b>Date:</b> %{x|%Y-%m-%d}<br><b>Prix Min EUR:</b> €%{y:.2f}<extra></extra>"
            )
        )
        fig_price.update_layout(
            template="plotly_white",
            hovermode="x unified",
            height=420,
            legend=legend_style_right(),
            margin=dict(l=50, r=220, t=50, b=40),
            yaxis_title="Prix",
            xaxis_title="Date",
            title="Meilleure offre (GBP et EUR)"
        )
        st.plotly_chart(fig_price, use_container_width=True)

    with col2:
        st.subheader(f"Détails négociants — {sel_date.date()}")
        if not df_stock.empty:
            df_disp = df_stock[["negociant","quantites","prix_unitaire","prix_eur_equiv"]].copy()
            df_disp.columns = ["Négociant","Quantités (btles)","Prix - GBP","Prix - EUR équiv."]
            df_disp["Quantités (btles)"] = df_disp["Quantités (btles)"].round(0).astype(int)
            df_disp["Prix - GBP"] = df_disp["Prix - GBP"].round(2)
            df_disp["Prix - EUR équiv."] = df_disp["Prix - EUR équiv."].round(2)

            styled = (
                df_disp.style
                .hide(axis="index")
                .format({
                    "Prix - GBP": lambda x: f"£{x:.2f}" if isinstance(x, (int,float,np.floating)) else x,
                    "Prix - EUR équiv.": lambda x: f"€{x:.2f}" if isinstance(x, (int,float,np.floating)) else x
                })
                .set_table_styles([
                    {'selector': 'th.col_heading.level0', 'props': [('text-align', 'center'), ('font-weight', 'bold')]},
                    {'selector': 'td', 'props': [('text-align', 'center')]},
                    {'selector': 'th.col_heading.level0:nth-child(1)', 'props': [('text-align', 'left')]},
                    {'selector': 'td.col0', 'props': [('text-align', 'left')]}
                ])
            )

            st.markdown(
                """
                <style>
                .center-table table { margin: auto; border-collapse: collapse; }
                .center-table th { background-color: #59040c !important; color: white !important; font-weight: bold; padding: 8px; }
                .center-table td { padding: 8px; text-align: center; }
                </style>
                """,
                unsafe_allow_html=True
            )
            st.markdown('<div class="center-table">' + styled.to_html() + '</div>', unsafe_allow_html=True)
        else:
            st.caption("Aucun négociant ce jour-là.")

    # Volumes agrégés (avec hover ventilation par négociant)
    st.subheader(f"Évolution des quantités — {vin_selected_display} — {millesime_selected} — {format_selected}")
    fig_volumes = go.Figure()
    fig_volumes.add_trace(
        Trace(
            x=df_stats["date"], y=df_stats["quantites"],
            mode="lines+markers",
            name="Quantités (btles)",
            line=dict(color='#b22222'),
            hovertext=df_stats["hover_text"],
            hoverinfo="text"
        )
    )
    fig_volumes.update_layout(
        template="plotly_white",
        hovermode="x unified",
        height=360,
        legend=legend_style_right(),
        margin=dict(l=50, r=220, t=40, b=40),
        yaxis_title="Quantités (bouteilles)",
        xaxis_title="Date",
        title="Quantités totales visibles"
    )
    st.plotly_chart(fig_volumes, use_container_width=True)