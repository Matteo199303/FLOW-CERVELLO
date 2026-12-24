import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor

# Impostazioni della pagina
st.set_page_config(page_title="Flow State Analyzer", layout="wide")

st.title("Θ Analisi dei Parametri del Flow Stato")
st.markdown("""
Questo programma interattivo mette in relazione i parametri neurobiologici dello stato di **Flow**
per capire come variano e quali sono gli indicatori principali che lo pilotano.
""")

# Sidebar per i controlli interattivi
st.sidebar.header("Opzioni di Generazione Dati")
n_soggetti = st.sidebar.slider("Numero di soggetti simulati", min_value=50, max_value=500, value=250, step=50)
seed = st.sidebar.number_input("Seed Casuale (per replicabilita)", value=42)

# Generazione controllata e sicura del dataset
@st.cache_data
def genera_dati(n_samples, random_seed):
    np.random.seed(random_seed)
    ipofrontalita = np.random.uniform(1, 10, n_samples)
    salience = np.random.uniform(1, 10, n_samples)
    central_exec = np.random.uniform(1, 10, n_samples)
    dmn = 11 - np.random.uniform(1, 10, n_samples)
    alfa_theta = np.random.uniform(1, 10, n_samples)
    neurochimica = np.random.uniform(1, 10, n_samples)

    rumore = np.random.normal(0, 1.5, n_samples)

    indice = (
        0.25 * ipofrontalita +
        0.15 * salience +
        0.20 * central_exec -
        0.10 * dmn +
        0.15 * alfa_theta +
        0.30 * neurochimica +
        rumore
    )
    # Normalizzazione sicura
    indice = (indice - indice.min()) / (indice.max() - indice.min()) * 100

    df = pd.DataFrame({
        'Ipofrontalita_Transitoria': ipofrontalita,
        'Salience_Network': salience,
        'Central_Executive_Network': central_exec,
        'Default_Mode_Network': dmn,
        'Onde_Alfa_Theta': alfa_theta,
        'Rilascio_Neurochimico': neurochimica,
        'Indice_Flow': indice
    })
    return df

df_flow = genera_dati(n_soggetti, seed)

# Layout a schede per una migliore UX web
tab1, tab2, tab3 = st.tabs(["Dataset Preview", "Matrice di Correlazione", "Indicatori Principali (ML)"])

with tab1:
    st.subheader("Anteprima dei Dati")
    st.dataframe(df_flow.head(50), use_container_width=True)

with tab2:
    st.subheader("Studio delle Variazioni e Correlazioni")
    fig, ax = plt.subplots(figsize=(10, 8))
    corr_matrix = df_flow.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='viridis', fmt='.2f', linewidths=0.5, ax=ax)
    ax.set_title('Matrice di Correlazione dei Parametri del Flow')
    st.pyplot(fig)

with tab3:
    st.subheader("Analisi di Importanza tramite Random Forest")
    X = df_flow.drop(columns=['Indice_Flow'])
    y = df_flow['Indice_Flow']

    regressor = RandomForestRegressor(n_estimators=100, random_state=seed)
    regressor.fit(X, y)

    importances = regressor.feature_importances_
    features_df = pd.DataFrame({
        'Parametro': X.columns,
        'Importanza_Relativa': importances
    }).sort_values(by='Importanza_Relativa', ascending=False)

    col1, col2 = st.columns([2, 1])
    with col1:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        # Usiamo hue per evitare il warning di deprecazione di seaborn
        sns.barplot(x='Importanza_Relativa', y='Parametro', data=features_df, hue='Parametro', palette='magma', legend=False, ax=ax2)
        ax2.set_title('Indicatori Chiave che Pilotano lo Stato di Flow')
        st.pyplot(fig2)
    with col2:
        st.write(features_df)
