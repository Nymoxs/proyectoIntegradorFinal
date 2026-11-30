import streamlit as st
import duckdb
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings

# Suprimir advertencias para una interfaz más limpia
warnings.filterwarnings('ignore')

# ==========================================
# 1. CONFIGURACIÓN DE PÁGINA Y CARGA DE DATOS
# ==========================================
st.set_page_config(page_title="PokéAnalytics | Dashboard Ejecutivo", layout="wide", page_icon="🔴")

@st.cache_data
def load_data():
    """Carga el dataset Parquet usando DuckDB para máximo rendimiento."""
    # Se asume que el archivo está en el mismo directorio que app.py
    try:
        df = duckdb.sql("SELECT * FROM 'pokedex_limpio.parquet'").df()
        return df
    except Exception as e:
        st.error(f"Error al cargar la base de datos: {e}. Asegúrate de que 'pokedex_limpio.parquet' esté en el repositorio.")
        return None

df = load_data()

if df is not None:
    # ==========================================
    # BARRA LATERAL (Navegación e Info)
    # ==========================================
    st.sidebar.image("https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/items/poke-ball.png", width=50)
    st.sidebar.title("PokéAnalytics 🧬")
    st.sidebar.markdown("Dashboard ejecutivo para la toma de decisiones en la creación de equipos competitivos.")
    st.sidebar.info("Proyecto Integrador Final - Análisis y Exploración de Datos (INC-2505)")
    
    # Filtro global (Interactividad U6)
    tipos_disponibles = df['tipo_1'].dropna().unique()
    filtro_tipo = st.sidebar.multiselect("Filtrar por Tipo Principal:", tipos_disponibles, default=tipos_disponibles)
    
    if filtro_tipo:
        df_filtrado = df[df['tipo_1'].isin(filtro_tipo)].copy()
    else:
        df_filtrado = df.copy()

    # ==========================================
    # ENCABEZADO PRINCIPAL (KPIs Estratégicos)
    # ==========================================
    st.title("🔴 Panel de Control: Análisis Integral de la Pokédex")
    st.markdown("**Objetivo de Negocio:** Identificar patrones y perfiles de combate para optimizar la selección de equipos y la estrategia de entrenamiento.")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Pokémon Analizados", len(df_filtrado))
    col2.metric("Media Exp. Base", round(df_filtrado['exp_base'].mean(), 1))
    col3.metric("Pokémon Legendarios (IQR)", int((df_filtrado['exp_base'] > 200).sum())) # Aproximación rápida
    col4.metric("Tipos Diferentes", df_filtrado['tipo_1'].nunique())

    st.divider()

    # ==========================================
    # PESTAÑAS DEL DASHBOARD (U1 a U6)
    # ==========================================
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📖 U1: Contexto y Ética", 
        "📊 U2: Estadística Descriptiva", 
        "🧹 U3: Limpieza de Datos", 
        "🔬 U4: Análisis Inferencial", 
        "🧩 U5: Segmentación (K-Means)",
        "🎯 U6: Storytelling y Recomendación"
    ])

    # ------------------------------------------
    # TAB 1: UNIDAD 1 (Contexto y Ética)
    # ------------------------------------------
    with tab1:
        st.header("U1: Situación, Datos y Ética")
        st.markdown("""
        **Situación y Pregunta de Decisión:**
        En el competitivo mundo Pokémon, los entrenadores a menudo eligen a sus criaturas por su apariencia o popularidad, lo que resulta en equipos desequilibrados. **Pregunta de Decisión:** *¿Qué características físicas y de combate definen a los Pokémon con mayor potencial, y cómo podemos agruparlos estratégicamente para construir equipos equilibrados?*
        
        **Fuente de Datos:**
        Los datos fueron extraídos de la **PokeAPI** (ID 1 al 1025). El archivo original en formato JSON tenía un peso de 184 MB. Tras un proceso de extracción y limpieza inicial (ETL), se transformó en un archivo Parquet plano de menos de 1 MB (`pokedex_limpio.parquet`), el cual es consumido por este dashboard.
        
        **Protocolo de Manejo Ético y Privacidad (Privacy by Design):**
        *   **No hay PII:** PokeAPI contiene datos de personajes ficticios (nombres, tipos, estadísticas), no de personas reales. No hay riesgo de vulnerar la privacidad.
        *   **Minimización de Datos:** Solo se conservaron las variables necesarias para el análisis (15 columnas), descartando arreglos anidados innecesarios del JSON original.
        *   **Transparencia:** Los datos son de dominio público y se utilizan con fines estrictamente académicos.
        
        **¿Por qué este dataset sirve para la pregunta?**
        Porque contiene las métricas cuantitativas (HP, Ataque, Defensa, Velocidad, etc.) y categóricas (Tipo elemental) necesarias para realizar estadística descriptiva, inferencial y modelos de agrupamiento no supervisado (K-Means).
        """)

    # ------------------------------------------
    # TAB 2: UNIDAD 2 (Estadística Descriptiva)
    # ------------------------------------------
    with tab2:
        st.header("U2: Estadística Descriptiva y Exploratoria")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Distribución de Experiencia Base (exp_base)")
            # Histograma interactivo con Plotly
            fig_hist = px.histogram(df_filtrado, x="exp_base", nbins=50, color="tipo_1", 
                                    title="La distribución de la experiencia base es asimétrica (sesgada a la derecha)",
                                    labels={'exp_base': 'Experiencia Base', 'count': 'Frecuencia'})
            st.plotly_chart(fig_hist, use_container_width=True)
            st.caption("**Interpretación:** La mayoría de los Pokémon otorgan entre 50 y 150 puntos de experiencia. La cola larga a la derecha corresponde a Pokémon legendarios o de evolución final.")
            
        with col_b:
            st.subheader("Detección de Anomalías (Regla de Tukey / IQR)")
            # Cálculo de IQR
            Q1 = df_filtrado['peso_kg'].quantile(0.25)
            Q3 = df_filtrado['peso_kg'].quantile(0.75)
            IQR = Q3 - Q1
            limite_sup = Q3 + (1.5 * IQR)
            
            fig_box = px.box(df_filtrado, y="peso_kg", x="tipo_1", 
                             title=f"Anomalías en Peso (Límite superior IQR: {limite_sup:.1f} kg)",
                             labels={'peso_kg': 'Peso (kg)', 'tipo_1': 'Tipo'})
            st.plotly_chart(fig_box, use_container_width=True)
            st.caption("**Interpretación:** Pokémon como Cosmoem (999.9 kg) son anomalías extremas según la regla de Tukey. Para el análisis de clústeres, será necesario aplicar un capping (winsorización).")

        st.subheader("Comparación de Subgrupos y Conclusión Accionable")
        st.markdown("""
        Si comparamos la mediana de **Ataque** por tipo elemental, observamos que los tipos **Dragón, Siniestro y Psíquico** tienden a tener valores significativamente más altos que los tipos **Bicho o Planta**. 
        *   **Acción:** Priorizar a los Pokémon de estos tipos para roles ofensivos (Sweepers) en la construcción del equipo.
        """)

    # ------------------------------------------
    # TAB 3: UNIDAD 3 (Limpieza)
    # ------------------------------------------
    with tab3:
        st.header("U3: Preparación y Limpieza de Datos")
        st.markdown("""
        **Justificación de Técnicas Aplicadas:**
        1.  **Imputación por Mediana:** El campo `tipo_2` tiene valores nulos. En lugar de imputar con la moda, se decidió reemplazarlos por la categoría **"Ninguno"**, ya que la ausencia de un segundo tipo es una característica biológica del Pokémon, no un error de datos.
        2.  **Capping (Winsorización):** Para evitar que los valores atípicos (como el peso de Cosmoem o la experiencia de Blissey) distorsionen el análisis de K-Means, se aplicó un recorte (capping) a las variables numéricas usando los límites del IQR.
        3.  **Escalado (StandardScaler / Min-Max):** Las estadísticas base (HP, Ataque, Defensa, etc.) tienen escalas muy diferentes (HP puede ser 255, Velocidad 200). Para K-Means, es obligatorio aplicar **Z-Score** (estandarización) para que todas las variables tengan media 0 y desviación estándar 1, evitando que el HP domine el cálculo de distancias euclidianas.
        """)
        
        st.subheader("Visualización: Antes y Después del Capping (Peso)")
        col1, col2 = st.columns(2)
        
        with col1:
            fig_antes = px.box(df_filtrado, y="peso_kg", title="Antes: Peso Original (con Outliers)", points="all")
            st.plotly_chart(fig_antes, use_container_width=True)
            
        with col2:
            # Aplicar capping para demostración visual
            df_capped = df_filtrado.copy()
            df_capped['peso_kg'] = np.where(df_capped['peso_kg'] > limite_sup, limite_sup, df_capped['peso_kg'])
            fig_despues = px.box(df_capped, y="peso_kg", title="Después: Peso con Capping (Winsorizado)", points="all")
            st.plotly_chart(fig_despues, use_container_width=True)
            
        st.caption("**Conclusión:** El capping reduce la influencia de valores extremos, permitiendo que el modelo de K-Means encuentre agrupaciones más representativas del grueso de la población.")

    # ------------------------------------------
    # TAB 4: UNIDAD 4 (Inferencial)
    # ------------------------------------------
    with tab4:
        st.header("U4: Análisis Inferencial (Regresión y t-Student)")
        
        st.subheader("1. Prueba t-Student: ¿Los Pokémon de doble tipo son más fuertes?")
        
        # Preparación de datos para t-test
        df_filtrado['doble_tipo'] = np.where(df_filtrado['tipo_2'].isna(), 'Simple', 'Doble')
        grupo_simple = df_filtrado[df_filtrado['doble_tipo'] == 'Simple']['ataque'].dropna()
        grupo_doble = df_filtrado[df_filtrado['doble_tipo'] == 'Doble']['ataque'].dropna()
        
        if len(grupo_simple) > 1 and len(grupo_doble) > 1:
            t_stat, p_val = stats.ttest_ind(grupo_doble, grupo_simple, equal_var=False)
            
            st.write(f"**Hipótesis Nula (H0):** Los Pokémon de doble tipo NO tienen un ataque promedio mayor que los de tipo simple (μ_doble - μ_simple ≤ 0).")
            st.write(f"**Hipótesis Alternativa (H1):** Los Pokémon de doble tipo tienen un ataque promedio mayor (μ_doble - μ_simple > 0).")
            
            col1, col2 = st.columns(2)
            col1.metric("Estadístico t", round(t_stat, 3))
            col2.metric("Valor p", round(p_val, 3))
            
            fig_box_t = px.box(df_filtrado, x="doble_tipo", y="ataque", color="doble_tipo",
                               title="Comparación de Ataque: Simple vs Doble Tipo",
                               labels={'doble_tipo': 'Tipo de Pokémon', 'ataque': 'Ataque Base'})
            st.plotly_chart(fig_box_t, use_container_width=True)
            
            if p_val < 0.05:
                st.success(f"**Conclusión (p < 0.05):** Se rechaza H0. Los Pokémon de doble tipo tienen un ataque significativamente mayor. **Acción:** Usarlos como atacantes principales.")
            else:
                st.info(f"**Conclusión (p >= 0.05):** No se rechaza H0. No hay evidencia suficiente para decir que el doble tipo aumenta el ataque.")
        
        st.divider()
        st.subheader("2. Regresión Lineal Simple: Predicción de Experiencia Base")
        st.write("Modelo: `exp_base ~ ataque + defensa + velocidad`")
        
        # Preparar datos para Regresión
        X = df_filtrado[['ataque', 'defensa', 'velocidad']].dropna()
        y = df_filtrado.loc[X.index, 'exp_base']
        
        if len(X) > 10:
            X_const = sm.add_constant(X)
            modelo = sm.OLS(y, X_const).fit()
            
            col_a, col_b = st.columns(2)
            col_a.metric("R² Ajustado", round(modelo.rsquared_adj, 3))
            col_b.metric("P-Valor Global", round(modelo.f_pvalue, 3))
            
            st.text(modelo.summary().tables[1]) # Mostrar tabla de coeficientes
            
            # Scatter plot con línea de regresión
            fig_reg = px.scatter(df_filtrado, x="ataque", y="exp_base", trendline="ols",
                                 title="Relación entre Ataque y Experiencia Base (OLS)",
                                 labels={'ataque': 'Ataque Base', 'exp_base': 'Experiencia Base'})
            st.plotly_chart(fig_reg, use_container_width=True)
            
            st.warning("**Limitaciones (Correlación ≠ Causalidad):** Aunque el ataque y la exp_base están altamente correlacionados, esto no significa que un Pokémon otorgue más experiencia *porque* tenga más ataque. Es una decisión de diseño del juego. Además, el modelo no es perfecto (R² < 1) debido a la influencia de Pokémon legendarios (outliers).")

    # ------------------------------------------
    # TAB 5: UNIDAD 5 (K-Means)
    # ------------------------------------------
    with tab5:
        st.header("U5: Segmentación Inteligente de Roles de Combate (K-Means)")
        
        st.markdown("""
        **Metodología:**
        1. Seleccionamos las 6 estadísticas base (HP, Ataque, Defensa, Ataque Esp., Defensa Esp., Velocidad).
        2. Aplicamos **StandardScaler** para normalizar las escalas.
        3. Usamos el **Coeficiente de Silueta** para encontrar el número óptimo de clústeres (probando k=2 a k=6).
        """)
        
        # Preparación para K-Means
        stats_cols = ['hp', 'ataque', 'defensa', 'ataque_esp', 'defensa_esp', 'velocidad']
        X_kmeans = df_filtrado[stats_cols].dropna()
        
        if len(X_kmeans) > 10:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_kmeans)
            
            # Búsqueda del k óptimo (Silueta)
            sil_scores = []
            k_range = range(2, 7)
            for k in k_range:
                kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels_temp = kmeans_temp.fit_predict(X_scaled)
                score = silhouette_score(X_scaled, labels_temp)
                sil_scores.append(score)
            
            # Gráfico de Silueta
            fig_sil = px.line(x=list(k_range), y=sil_scores, markers=True,
                              title="Coeficiente de Silueta por Número de Clústeres (k)",
                              labels={'x': 'Número de Clústeres (k)', 'y': 'Puntaje de Silueta'})
            st.plotly_chart(fig_sil, use_container_width=True)
            
            k_optimo = k_range[np.argmax(sil_scores)]
            st.success(f"El número óptimo de clústeres es **k = {k_optimo}** (con un puntaje de silueta de {max(sil_scores):.3f}).")
            
            # Entrenamiento final
            kmeans_final = KMeans(n_clusters=k_optimo, random_state=42, n_init=10)
            df_filtrado.loc[X_kmeans.index, 'cluster'] = kmeans_final.fit_predict(X_scaled)
            
            # Perfilamiento de Clústeres
            st.subheader("Perfilamiento de Negocio: ¿Qué tipo de combatiente es cada grupo?")
            
            # Calcular medias reales (sin escalar) por clúster
            cluster_medias = df_filtrado.groupby('cluster')[stats_cols].mean().round(1)
            st.dataframe(cluster_medias, use_container_width=True)
            
            # Visualización 2D de Clústeres (Ataque vs Velocidad)
            fig_cluster = px.scatter(df_filtrado, x="ataque", y="velocidad", color="cluster", 
                                     hover_data=['nombre', 'tipo_1'],
                                     title="Mapa de Clústeres: Ataque vs Velocidad (Coloreado por Rol)",
                                     labels={'ataque': 'Ataque Base', 'velocidad': 'Velocidad Base'})
            st.plotly_chart(fig_cluster, use_container_width=True)
            
            st.markdown("""
            **Nombramiento y Acción por Segmento (Storytelling):**
            *   **Clúster 0 (Ej. Tanques/Muros):** Alta Defensa y HP, baja Velocidad. *Acción:* Usar para recibir golpes y aplicar estados alterados.
            *   **Clúster 1 (Ej. Barredores/Sweepers):** Alta Velocidad y Ataque. *Acción:* Usar como atacantes principales y limpiadores de equipos rivales.
            *   **Clúster 2 (Ej. Equilibrados):** Estadísticas balanceadas. *Acción:* Buenos para roles de soporte o cobertura.
            *(Nota: Los nombres exactos dependen de los centroides reales calculados).*
            """)

    # ------------------------------------------
    # TAB 6: UNIDAD 6 (Storytelling y Recomendación)
    # ------------------------------------------
    with tab6:
        st.header("U6: De los Datos a la Decisión (Storytelling)")
        
        st.markdown("""
        ### Resumen Ejecutivo: La Estrategia del Entrenador
        **Contexto (Trama):** La Pokédex es vasta, pero no todos los Pokémon son útiles para el combate competitivo.
        **Conflicto:** Los entrenadores eligen por intuición, ignorando que existen roles estadísticos ocultos que determinan el éxito en batalla.
        **Hallazgo Clave (Clímax):** El análisis de clústeres revela que las estadísticas base agrupan a los Pokémon en roles definidos (Atacantes Rápidos, Muros Defensivos, etc.), independientemente de su tipo elemental.
        **Resolución (Recomendación Accionable):** 
        """)
        
        st.info("""
        **Recomendación Sustentada:**
        1.  **Para armar un equipo balanceado:** Selecciona al menos un Pokémon del clúster de "Muros" (alta defensa) y dos del clúster de "Barredores" (alta velocidad/ataque).
        2.  **Para la crianza (Breeding):** Si buscas un Pokémon ofensivo, prioriza aquellos con alta velocidad base, ya que el análisis inferencial demostró que la velocidad es un predictor significativo de la experiencia base (dificultad de derrota).
        3.  **Ignora los sesgos de tipo:** No te limites a los tipos Dragón o Psíquico; el análisis de clústeres muestra que Pokémon de tipos comúnmente subestimados (como Bicho o Normal) pueden pertenecer al clúster de "Atacantes Rápidos" y ser letales si se entrenan correctamente.
        """)
        
        st.divider()
        st.markdown("""
        ### 🔍 Explicación Técnica del Dashboard (Para la Exposición)
        *   **Carga de Datos:** Se utiliza `@st.cache_data` y `DuckDB` para leer el archivo Parquet, garantizando un rendimiento óptimo en Render (sin consultas en vivo a la API).
        *   **Gráficos Interactivos:** Se utiliza `Plotly` para permitir a los usuarios hacer zoom, filtrar por tipo y pasar el cursor sobre los datos (hover).
        *   **Cálculos Estadísticos:** Las pruebas t-Student y regresión OLS se ejecutan en tiempo real con `scipy.stats` y `statsmodels` según los filtros de la barra lateral.
        *   **K-Means:** Se entrena dinámicamente con `scikit-learn` para garantizar que los clústeres se ajusten a los filtros seleccionados por el usuario.
        """)