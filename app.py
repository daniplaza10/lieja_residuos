import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
from datetime import datetime, timedelta

# ==========================================
# CONFIGURACIÓN DE PÁGINA
# ==========================================
st.set_page_config(
    page_title="Gestión Inteligente de Residuos - Liège",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CORRECCIÓN DE ESTILOS CSS (LEGIBILIDAD)
# ==========================================
# Se inyecta CSS específico para garantizar contraste en las tarjetas de métricas.
# Se fuerza el color del texto a gris oscuro/negro sobre un fondo gris muy claro.
st.markdown("""
<style>
    /* Contenedor principal de la métrica */
    div[data-testid="metric-container"] {
        background-color: #F0F2F6; /* Fondo gris suave */
        border: 1px solid #D6D6D6;
        padding: 10px 15px;
        border-radius: 8px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        color: #31333F; /* Color base del texto */
    }

    /* Forzar color para la etiqueta (Título de la métrica) */
    div[data-testid="metric-container"] label[data-testid="stMetricLabel"] {
        color: #31333F !important;
        font-weight: 600;
    }

    /* Forzar color para el valor numérico */
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #000000 !important; /* Negro puro para máximo contraste */
    }
    
    /* Asegurar que el icono de ayuda (?) sea visible si existe */
    div[data-testid="metric-container"] [data-testid="stMetricLabel"] svg {
        fill: #31333F !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 1. CARGA Y LIMPIEZA DE DATOS (ETL)
# ==========================================

@st.cache_data
def load_data(file_path):
    """
    Carga el CSV, limpia columnas, gestiona fechas y coordenadas.
    Genera datos simulados para 'Nivel de Llenado' ya que no existen en el original.
    """
    try:
        # Carga con delimitador punto y coma
        df = pd.read_csv(file_path, sep=';')
        
        # Normalización de nombres de columnas
        df.columns = [c.strip().replace(' ', '_').lower() for c in df.columns]
        
        # Conversión de Geo Point a Lat/Lon
        if 'geo_point' in df.columns:
            coords = df['geo_point'].str.split(',', expand=True)
            # A veces vienen como [lat, lon] o [lon, lat], ajustamos según formato estándar Lieja (aprox 50.6 lat)
            df['lat'] = coords[0].astype(float)
            df['lon'] = coords[1].astype(float)
        
        # Conversión de fechas
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Eliminar filas sin fecha o coordenadas válidas
        df = df.dropna(subset=['date', 'lat', 'lon'])
        
        # Extracción de nuevas variables temporales
        df['dia_semana'] = df['date'].dt.day_name()
        df['mes'] = df['date'].dt.month_name()
        df['dia_semana_num'] = df['date'].dt.weekday  # 0=Lunes, 6=Domingo
        df['mes_num'] = df['date'].dt.month
        
        # Extraer hora de inicio numérica
        if 'heure_de_début' in df.columns:
             df['hora_inicio'] = df['heure_de_début'].astype(str).str.extract(r'(\d+)').astype(float)
        else:
            df['hora_inicio'] = 9.0 # Valor por defecto

        # ----------------------------------------------------------------
        # SIMULACIÓN DE DATOS (Nivel de Llenado)
        # ----------------------------------------------------------------
        np.random.seed(42)
        factor_dia = df['dia_semana_num'].apply(lambda x: 1.3 if x >= 4 else 0.8)
        ruido = np.random.normal(loc=0, scale=2, size=len(df))
        
        df['nivel_llenado_simulado'] = 45 + (factor_dia * 25) + ruido
        df['nivel_llenado_simulado'] = df['nivel_llenado_simulado'].clip(0, 100).round(1)

        return df

    except Exception as e:
        st.error(f"Error crítico al cargar datos: {e}")
        return pd.DataFrame()

# Carga inicial de datos
DATA_FILE = 'dechets-speciaux-des-menages.csv'
df_raw = load_data(DATA_FILE)

# Manejo de archivo no encontrado o vacío
if df_raw.empty:
    st.warning("⚠️ No se encontró el archivo de datos localmente.")
    uploaded_file = st.sidebar.file_uploader("Por favor, sube el archivo CSV manualmente", type=['csv'])
    if uploaded_file is not None:
        df_raw = load_data(uploaded_file)
    else:
        st.stop()

# ==========================================
# 2. BARRA LATERAL (SIDEBAR) Y FILTROS
# ==========================================

st.sidebar.header("🎛️ Panel de Control")
st.sidebar.markdown("Use estos filtros para segmentar la información en todas las pestañas.")

# Filtro: Rango de Fechas
min_date = df_raw['date'].min().date()
max_date = df_raw['date'].max().date()

start_date, end_date = st.sidebar.date_input(
    "Seleccionar rango de fechas:",
    [min_date, max_date],
    min_value=min_date,
    max_value=max_date
)

# Filtro: Código Postal
all_zips = sorted(df_raw['code_postal'].unique())
selected_zips = st.sidebar.multiselect(
    "Filtrar por Código Postal:", 
    all_zips, 
    default=all_zips,
    help="Seleccione uno o varios códigos postales para ver zonas específicas."
)

st.sidebar.info(f"📅 Datos cargados desde {min_date} hasta {max_date}")

# Aplicación de filtros
mask = (
    (df_raw['date'].dt.date >= start_date) & 
    (df_raw['date'].dt.date <= end_date) & 
    (df_raw['code_postal'].isin(selected_zips))
)
df_filtered = df_raw[mask].copy()

# ==========================================
# 3. INTERFAZ PRINCIPAL (TABS)
# ==========================================

st.title("🚛 Plataforma de Gestión de Residuos Especiales - Liège")
st.markdown("""
Bienvenido al sistema de inteligencia urbana para la gestión de residuos peligrosos. 
Esta herramienta permite a los administradores **monitorizar** el estado de la recogida, **analizar** patrones históricos y **optimizar** las rutas de los camiones para ahorrar combustible y tiempo.
""")

# Creación de pestañas para organizar el contenido
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Visión General", 
    "🔍 Análisis Detallado", 
    "🤖 Modelo Predictivo", 
    "🚚 Optimización de Rutas"
])

# ----------------------------------------------------------------
# TAB 1: VISIÓN GENERAL (Overview)
# ----------------------------------------------------------------
with tab1:
    st.header("Estado Actual del Servicio")
    st.markdown("Resumen ejecutivo de los puntos de recogida programados en el rango de fechas seleccionado.")
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Puntos Activos", len(df_filtered), help="Total de paradas programadas filtradas.")
    col2.metric("Llenado Promedio", f"{df_filtered['nivel_llenado_simulado'].mean():.1f}%", delta_color="inverse", help="Promedio de llenado estimado en los contenedores.")
    col3.metric("Comunas Cubiertas", df_filtered['commune'].nunique(), help="Número de distritos únicos atendidos.")
    col4.metric("Horas de Servicio", f"{len(df_filtered) * 4} h", help="Estimación basada en 4h por punto.")

    st.divider()

    col_map, col_list = st.columns([2, 1])
    
    with col_map:
        st.subheader("📍 Mapa de Puntos de Recogida")
        st.markdown("*Pase el ratón sobre los puntos para ver detalles. El color indica el nivel de llenado.*")
        if not df_filtered.empty:
            fig_map = px.scatter_mapbox(
                df_filtered, 
                lat="lat", lon="lon", 
                color="nivel_llenado_simulado",
                size="nivel_llenado_simulado",
                hover_name="rue",
                hover_data=["date", "horaire", "code_postal"],
                color_continuous_scale="RdYlGn_r", # Verde bajo, Rojo alto
                zoom=11, height=500,
                labels={'nivel_llenado_simulado': '% Llenado'}
            )
            fig_map.update_layout(mapbox_style="open-street-map")
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.warning("No hay datos para mostrar en el mapa con los filtros actuales.")

    with col_list:
        st.subheader("📋 Próximas Recogidas")
        st.write("Listado de las próximas ubicaciones programadas:")
        st.dataframe(
            df_filtered[['date', 'rue', 'code_postal', 'nivel_llenado_simulado']].sort_values('date').head(15),
            hide_index=True,
            use_container_width=True
        )

# ----------------------------------------------------------------
# TAB 2: ANÁLISIS DETALLADO
# ----------------------------------------------------------------
with tab2:
    st.header("Análisis Exploratorio de Datos (EDA)")
    st.markdown("Profundice en los patrones de comportamiento de la generación de residuos.")

    # Fila 1: Histograma y Evolución Temporal
    row1_col1, row1_col2 = st.columns(2)

    with row1_col1:
        st.subheader("📊 Distribución del Nivel de Llenado")
        st.markdown("""
        **¿Qué muestra este gráfico?** Un histograma que agrupa los contenedores según su porcentaje de llenado.
        **Interpretación:** Una concentración de barras a la derecha indica que muchos contenedores están cerca de desbordarse.
        """)
        fig_hist = px.histogram(
            df_filtered, 
            x="nivel_llenado_simulado", 
            nbins=20, 
            title="Frecuencia de Niveles de Llenado",
            color_discrete_sequence=['#636EFA'],
            labels={'nivel_llenado_simulado': '% Llenado', 'count': 'Frecuencia'}
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with row1_col2:
        st.subheader("📅 Evolución Temporal de Eventos")
        st.markdown("""
        **¿Qué muestra este gráfico?** El número de eventos de recogida programados a lo largo del tiempo.
        **Interpretación:** Permite identificar picos estacionales o valles en el servicio.
        """)
        # Agrupación por mes
        df_time = df_filtered.set_index('date').resample('ME').size().reset_index(name='count')
        fig_line = px.line(
            df_time, 
            x='date', y='count', 
            markers=True,
            title="Eventos de Recogida por Mes",
            labels={'date': 'Fecha', 'count': 'Nº Recogidas'}
        )
        st.plotly_chart(fig_line, use_container_width=True)

    st.divider()

    # Fila 2: Heatmap y Scatter
    row2_col1, row2_col2 = st.columns(2)

    with row2_col1:
        st.subheader("🔥 Mapa de Calor: Día vs Código Postal")
        st.markdown("""
        **¿Qué muestra este gráfico?** La intensidad promedio de llenado cruzando el día de la semana con la zona (CP).
        **Interpretación:** Cuadros oscuros indican combinaciones críticas que requieren atención prioritaria.
        """)
        # Pivot table para heatmap
        pivot_table = df_filtered.pivot_table(index='dia_semana', columns='code_postal', values='nivel_llenado_simulado', aggfunc='mean')
        # Reordenar días
        days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        pivot_table = pivot_table.reindex(days_order)
        
        fig_heat = px.imshow(
            pivot_table, 
            text_auto=".0f", 
            aspect="auto",
            color_continuous_scale="Reds",
            title="Intensidad de Llenado Promedio"
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    with row2_col2:
        st.subheader("⏰ Relación Hora vs Llenado")
        st.markdown("""
        **¿Qué muestra este gráfico?** Si existe correlación entre la hora de inicio del servicio y cuánto residuo se encuentra.
        """)
        fig_scatter = px.scatter(
            df_filtered, 
            x="hora_inicio", 
            y="nivel_llenado_simulado",
            color="dia_semana",
            title="Hora de Inicio vs. Nivel de Llenado",
            labels={'hora_inicio': 'Hora del día (24h)', 'nivel_llenado_simulado': '% Llenado'}
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

# ----------------------------------------------------------------
# TAB 3: MODELO PREDICTIVO
# ----------------------------------------------------------------
with tab3:
    st.header("Inteligencia Artificial: Predicción de Demanda")
    st.info("""
    Este módulo utiliza un algoritmo de **Random Forest** para aprender de los datos históricos y predecir el llenado futuro.
    """)

    col_ml_config, col_ml_results = st.columns([1, 2])

    with col_ml_config:
        st.subheader("Entrenamiento")
        n_estimators = st.slider("Complejidad del Modelo (Árboles)", 10, 300, 100)
        test_size = st.slider("Tamaño del set de prueba (%)", 10, 40, 20)
        
        btn_train = st.button("🚀 Entrenar Modelo Nuevo")

    if btn_train:
        with st.spinner("Entrenando algoritmo..."):
            # Preparación de datos
            df_ml = df_raw.copy()
            le = LabelEncoder()
            df_ml['rue_encoded'] = le.fit_transform(df_ml['rue'].astype(str))
            
            features = ['dia_semana_num', 'mes_num', 'code_postal', 'rue_encoded', 'hora_inicio']
            target = 'nivel_llenado_simulado'
            
            X = df_ml[features].fillna(0)
            y = df_ml[target]
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)
            
            model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Guardar resultados en session state
            st.session_state['mae'] = mean_absolute_error(y_test, y_pred)
            st.session_state['r2'] = r2_score(y_test, y_pred)
            st.session_state['y_test'] = y_test
            st.session_state['y_pred'] = y_pred
            st.session_state['trained'] = True

    with col_ml_results:
        if 'trained' in st.session_state:
            st.subheader("Resultados del Modelo")
            m1, m2 = st.columns(2)
            m1.metric("MAE (Error Medio Absoluto)", f"{st.session_state['mae']:.2f}%")
            m2.metric("R² (Score)", f"{st.session_state['r2']:.2f}")
            
            st.write("Comparativa: Valores Reales vs Predichos")
            fig_pred = px.scatter(
                x=st.session_state['y_test'], 
                y=st.session_state['y_pred'], 
                labels={'x': 'Valor Real (Observado)', 'y': 'Valor Predicho (IA)'},
                opacity=0.6
            )
            fig_pred.add_shape(type="line", line=dict(dash='dash', color='gray'), x0=0, y0=0, x1=100, y1=100)
            st.plotly_chart(fig_pred, use_container_width=True)
        else:
            st.info("👈 Ajuste los parámetros y pulse 'Entrenar Modelo' para ver los resultados.")

# ----------------------------------------------------------------
# TAB 4: OPTIMIZACIÓN DE RUTAS
# ----------------------------------------------------------------
with tab4:
    st.header("Optimización Logística de Rutas")
    st.markdown("""
    Esta herramienta utiliza una heurística de **Vecino Más Cercano** con priorización para generar la ruta más eficiente.
    """)
    
    st.divider()

    # --- CONFIGURACIÓN DE RUTA ---
    col_route_params, col_route_map = st.columns([1, 2])

    with col_route_params:
        st.subheader("Parámetros de Ruta")
        
        # 1. Selector de fecha
        dates_available = sorted(df_raw['date'].dt.date.unique())
        selected_route_date = st.selectbox("1. Fecha de Recogida", dates_available)
        
        # 2. Selector de Depósito
        DEPOTS = {
            "Centro Operativo (Centro)": {'lat': 50.633, 'lon': 5.570},
            "Depósito Norte (Herstal)": {'lat': 50.660, 'lon': 5.600},
            "Depósito Sur (Angleur)": {'lat': 50.600, 'lon': 5.590}
        }
        depot_name = st.selectbox("2. Punto de Salida", list(DEPOTS.keys()))
        start_coords = DEPOTS[depot_name]
        
        # 3. Slider de Umbral
        priority_threshold = st.slider(
            "3. Umbral de Prioridad (% Llenado)", 
            0, 100, 75,
            help="Los contenedores con llenado superior a este valor tendrán prioridad."
        )

        btn_calc_route = st.button("🔄 Generar Ruta Óptima", type="primary")

    # --- CÁLCULO Y VISUALIZACIÓN ---
    with col_route_map:
        if btn_calc_route:
            # Filtrar datos
            df_route = df_raw[df_raw['date'].dt.date == selected_route_date].copy()
            
            if df_route.empty:
                st.error("No hay recogidas programadas para esta fecha.")
            else:
                # Algoritmo Heurístico
                points = df_route[['lat', 'lon', 'rue', 'nivel_llenado_simulado', 'horaire']].to_dict('records')
                current_pos = {'lat': start_coords['lat'], 'lon': start_coords['lon'], 'rue': depot_name, 'type': 'start', 'orden': 0}
                
                route_ordered = [current_pos]
                unvisited = points.copy()
                
                total_distance_deg = 0 # Distancia aproximada en grados
                
                step_counter = 1
                while unvisited:
                    nearest_point = None
                    min_score = float('inf') 
                    idx_nearest = -1
                    
                    for i, point in enumerate(unvisited):
                        # Distancia Euclidiana
                        dist = np.sqrt((current_pos['lat']-point['lat'])**2 + (current_pos['lon']-point['lon'])**2)
                        
                        # Priorización
                        score = dist
                        if point['nivel_llenado_simulado'] >= priority_threshold:
                            score = dist * 0.6 
                        
                        if score < min_score:
                            min_score = score
                            real_dist_for_sum = dist
                            nearest_point = point
                            idx_nearest = i
                    
                    if nearest_point:
                        total_distance_deg += real_dist_for_sum
                        current_pos = nearest_point
                        current_pos['type'] = 'stop'
                        current_pos['orden'] = step_counter
                        route_ordered.append(current_pos)
                        unvisited.pop(idx_nearest)
                        step_counter += 1
                
                # Conversión aprox de grados a km
                estimated_km = total_distance_deg * 100 
                
                df_optimized = pd.DataFrame(route_ordered)
                
                # --- RESULTADOS ---
                st.success(f"Ruta calculada con éxito para {len(df_optimized)-1} paradas.")
                
                # Métricas de Ruta
                rm1, rm2, rm3 = st.columns(3)
                rm1.metric("Distancia Est.", f"{estimated_km:.1f} km")
                rm2.metric("Paradas Totales", len(df_optimized)-1)
                rm3.metric("Paradas Críticas", len(df_route[df_route['nivel_llenado_simulado'] >= priority_threshold]))

                # Mapa de Ruta
                fig_route = go.Figure()

                # Trazar línea de ruta
                fig_route.add_trace(go.Scattermapbox(
                    mode="lines+markers+text",
                    lat=df_optimized['lat'],
                    lon=df_optimized['lon'],
                    marker={'size': 12, 'color': 'blue'},
                    line={'width': 3, 'color': 'red'},
                    text=df_optimized['orden'].astype(str),
                    textposition="top right",
                    hovertext=df_optimized['rue'],
                    name="Ruta"
                ))

                # Destacar Inicio
                fig_route.add_trace(go.Scattermapbox(
                    mode="markers",
                    lat=[start_coords['lat']],
                    lon=[start_coords['lon']],
                    marker={'size': 15, 'color': 'green', 'symbol': 'star'},
                    name="Depósito"
                ))

                # Configuración Layout MAPBOX
                fig_route.update_layout(
                    mapbox={
                        "style": "open-street-map",
                        "zoom": 11,
                        "center": {"lat": 50.63, "lon": 5.57}
                    },
                    height=500,
                    margin={"r":0,"t":30,"l":0,"b":0},
                    title=f"Secuencia de Ruta - {selected_route_date}"
                )

                st.plotly_chart(fig_route, use_container_width=True)
                
                # Tabla de Secuencia
                st.write("📝 **Hoja de Ruta para el Conductor**")
                display_cols = ['orden', 'rue', 'horaire', 'nivel_llenado_simulado']
                st.dataframe(
                    df_optimized[df_optimized['type']=='stop'][display_cols],
                    use_container_width=True
                )

# ==========================================
# FOOTER
# ==========================================
st.markdown("---")
st.caption("Desarrollado con Python y Streamlit | Datos de Open Data Wallonie-Bruxelles | Simulación con fines demostrativos.")

