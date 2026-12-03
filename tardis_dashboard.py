import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import altair as alt
import plotly.express as px

st.set_page_config(
    page_title="Tardis Dashboard - Analyses des retards",
    layout="wide")

alt.themes.enable("dark")

df = pd.read_csv("cleaned_dataset.csv", sep=',')

with st.sidebar:
    st.title('Station Dashdoard')

    station_departure = sorted(df["Departure station"].dropna().unique())
    station_arrival = sorted(df["Arrival station"].dropna().unique())
    years = sorted(df["an_née"].dropna().unique())
    day_weeks = sorted(df["jour_semaine"].dropna().unique())
    
    selected_year = st.selectbox("Année", years, index=len(years)-1)
    selected_departure = st.multiselect("Station de départ", station_departure)
    selected_arrival = st.multiselect("Station d'arrivée", station_arrival)
    selected_days = st.multiselect("jours de la semaine", day_weeks)

df_filtered = df[df["an_née"] == selected_year]

if selected_departure:
    df_filtered = df_filtered[df_filtered["Departure station"].isin(selected_departure)]
if selected_arrival:
    df_filtered = df_filtered[df_filtered["Arrival station"].isin(selected_arrival)]
if selected_days:
    df_filtered = df_filtered[df_filtered["jour_semaine"].isin(selected_days)]

st.title("Tableau de bord du SNCF - Analyse de  retard")

st.markdown(
    f"### Information de l'année {selected_year}, "
    f"{len(selected_departure) if selected_departure else 'toutes'} station depart, "
    f"{len(selected_arrival) if selected_arrival else 'toutes'} station arrivée, "
    f"jours selectionnés : {', '.join(selected_days) if selected_days else 'tous'} "
)

st.subheader("Distribution des retards moyens a l'arrivée (minutes)")

fig, ax = plt.subplots(figsize=(10, 7))
sns.histplot(
    df_filtered["Average delay of all trains at arrival"].dropna(),
    bins=20,
    kde=True,
    ax=ax,
    color="crimson",
)
ax.set_xlabel("Délai en min")
ax.set_ylabel("Nombre de jours")
st.pyplot(fig)

st.subheader("Retard moyen a l'arriver par station de départ")

retards_par_gars = (
    df_filtered.groupby("Departure station")["Average delay of all trains at arrival"]
    .mean()
    .sort_values(ascending=False)
)

st.bar_chart(retards_par_gars)

st.subheader("Causes des retards (%)")

slot_pct = [
    "Pct delay due to external causes",
    "Pct delay due to infrastructure",
    "Pct delay due to traffic management",
    "Pct delay due to rolling stock",
    "Pct delay due to station management and equipment reuse",
    "Pct delay due to passenger handling (crowding, disabled persons, connections)",
]

causes_moyennes= df_filtered[slot_pct].mean().sort_values(ascending=False)

st.bar_chart(causes_moyennes)

st.subheader(" Correlation des Facteurs liés aux retards")
corr = df_filtered[slot_pct + ["Average delay of all trains at arrival"]].corr()

fig2, ax2 = plt.subplots(figsize=(10, 7))
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax2)
st.pyplot(fig2)

st.subheader("Statistiques clès")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Nombre total de trains",
        value=int(df_filtered["Number of scheduled trains"].sum()),
    )
with col2:
    st.metric(
        label="Nombre de trains annuler",
        value=int(df_filtered["Number of cancelled trains"].sum()),
    )
with col3:
    st.metric(
        label="Délai d'arriver moyen des trains (minutes)",
        value=round(df_filtered["Average delay of all trains at arrival"].mean(), 2),
    )

    st.markdown("---")
    st.markdown("2025 SNCF Data Analysis Service - Project TARDIS")