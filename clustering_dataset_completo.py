# clustering_dataset_completo.py
# 
# Análisis de clustering con K-means usando coseno de similaridad para datasets grandes.
# Este script aplica K-means con normalización L2, lo que efectivamente convierte
# la métrica euclidiana en coseno de similaridad. Maneja datasets grandes mediante
# submuestreo estratificado cuando es necesario, preservando la representatividad estadística.
#
# Autor: Aether
# Fecha: Octubre 2025

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder, Normalizer
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.utils import resample
from sklearn.metrics import silhouette_score
import warnings
import time

# Suprimimos las advertencias de futuras deprecaciones para mantener el output limpio
warnings.filterwarnings("ignore", category=FutureWarning)


def ejecutar_analisis_clustering_completo(filepath="dataset_final.csv", max_samples=5000, n_clusters=4, mostrar_graficos=True):
    """
    Función principal que ejecuta el análisis de clustering completo con K-means
    usando coseno de similaridad (normalización L2).
    
    Cuando el dataset es demasiado grande para t-SNE (más de max_samples), 
    aplicamos un submuestreo estratificado que mantiene las proporciones 
    originales de las variables categóricas importantes como el sexo.
    
    Args:
        filepath: Ruta al archivo CSV con los datos
        max_samples: Límite de registros para evitar que t-SNE tarde demasiado
        n_clusters: Cuántos clusters queremos identificar con K-means
        mostrar_graficos: Si True, muestra las gráficas con plt.show(). Si False, solo guarda las imágenes.
    
    Returns:
        None - Los resultados se guardan en archivos y visualizaciones
    """
    
    # Iniciamos el cronómetro para todo el análisis
    tiempo_inicio_total = time.time()
    
    print("="*80)
    print("ANÁLISIS DE CLUSTERING K-MEANS CON COSENO DE SIMILARIDAD")
    print("="*80)
    
    ######################################################################################
    # Carga inicial del dataset
    ######################################################################################

    try:
        print(f"\nCargando dataset: {filepath}")
        df = pd.read_csv(filepath)
        print(f"Dataset cargado exitosamente: {df.shape[0]:,} filas y {df.shape[1]} columnas")
        print(f"Tamaño en memoria: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
        
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo '{filepath}'")
        return
    except Exception as e:
        print(f"Error al cargar el archivo: {e}")
        return

    # Aplicamos submuestreo si el dataset es muy grande
    # Esto es necesario porque t-SNE tiene complejidad O(n^2) y se vuelve 
    # prohibitivamente lento con muchos datos
    df_original_size = len(df)
    
    if len(df) > max_samples:
        print(f"\nAplicando submuestreo estratificado")
        print(f"Reduciendo dataset de {len(df):,} a {max_samples:,} registros...")
        
        # Intentamos mantener la distribución por sexo si la columna existe
        if 'Sexo' in df.columns:
            print("\nDistribución original por Sexo:")
            sex_dist_original = df['Sexo'].value_counts(normalize=True)
            print(sex_dist_original)
            
            try:
                # El submuestreo estratificado mantiene las proporciones originales
                df = resample(df, 
                            n_samples=max_samples, 
                            random_state=42, 
                            stratify=df['Sexo'])
                
                # Verificamos que efectivamente se mantuvo la proporción
                print("\nDistribución después del submuestreo:")
                sex_dist_new = df['Sexo'].value_counts(normalize=True)
                print(sex_dist_new)
                
            except Exception as e:
                print(f"Advertencia: No se pudo estratificar por Sexo: {e}")
                print("Aplicando submuestreo aleatorio simple...")
                df = resample(df, n_samples=max_samples, random_state=42)
        else:
            print("Columna 'Sexo' no encontrada. Usando submuestreo aleatorio...")
            df = resample(df, n_samples=max_samples, random_state=42)
        
        print(f"Submuestreo completado: {len(df):,} registros ({(len(df)/df_original_size)*100:.1f}% del total)")
    else:
        print(f"Dataset suficientemente pequeño ({len(df):,} registros), no requiere submuestreo")

    # Preprocesamiento: selección y limpieza de variables
    print("\nPaso 1: Preprocesando datos")
    
    # Definimos las columnas que nos interesan para el análisis
    # Separamos por tipo de variable para mayor claridad
    demographic_cols = ['Edad', 'Sexo']
    time_usage_cols = [
        'TiempoTrabajoLV', 'TiempoTrabajoSD', 'TiempoTrasladoLV', 'TiempoTrasladoSD',
        'QuehaceresDomésticosLV', 'QuehaceresDomésticosSD'
    ]
    sentiment_cols = [
        'SentimientoTrabajo', 'SentimientoEstudio', 'SentimientoQuehaceresHogar',
        'SentimientoOcioConvivencia', 'SentimientoVidaFamiliar', 'SentimientoVidaAfectiva',
        'SentimientoVidaSocial', 'SentimientoVivienda', 'SentimientoSituaciónEconómica',
        'SentimientoTraslado', 'SentimientoTramitesPagos', 'SentimientoFelicidadGeneral'
    ]
    
    # Verificamos cuáles de estas columnas realmente existen en nuestros datos
    available_cols = []
    missing_cols = []
    
    all_desired_cols = demographic_cols + time_usage_cols + sentiment_cols
    for col in all_desired_cols:
        if col in df.columns:
            available_cols.append(col)
        else:
            missing_cols.append(col)
    
    print(f"Columnas encontradas: {len(available_cols)} de {len(all_desired_cols)}")
    if missing_cols:
        print(f"Columnas faltantes: {missing_cols}")
    
    # Creamos un subset del dataframe solo con las columnas que nos interesan
    df_clustering = df[available_cols].copy()
    
    # Revisamos si hay valores faltantes que necesitemos manejar
    print(f"\nRevisando valores faltantes:")
    missing_values = df_clustering.isnull().sum()
    if missing_values.sum() > 0:
        print(missing_values[missing_values > 0])
    else:
        print("No hay valores faltantes")
    
    # Rellenamos valores faltantes usando la media para numéricas y la moda para categóricas
    df_clustering = df_clustering.fillna(df_clustering.mean(numeric_only=True))
    df_clustering = df_clustering.fillna(df_clustering.mode().iloc[0])
    
    print(f"Dataset limpio final: {df_clustering.shape}")

    # Transformación de características
    print("\nPaso 2: Transformando características para clustering")
    
    # K-means requiere que todas las variables sean numéricas y estén en escalas similares
    # Separamos numéricas de categóricas para aplicar las transformaciones apropiadas
    numeric_cols = df_clustering.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_clustering.select_dtypes(include=['object']).columns.tolist()
    
    print(f"Variables numéricas: {len(numeric_cols)}")
    print(f"Variables categóricas: {len(categorical_cols)}")
    
    # StandardScaler normaliza las numéricas (media=0, desv.std=1)
    # OneHotEncoder convierte las categóricas en variables dummy binarias
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
        ],
        remainder='passthrough'
    )
    
    X = preprocessor.fit_transform(df_clustering)
    print(f"Matriz de características transformada: {X.shape}")
    
    # *** COSENO DE SIMILARIDAD: Clave del algoritmo ***
    # Aplicamos normalización L2 a todos los vectores para que tengan magnitud unitaria.
    # Esto convierte la distancia euclidiana de K-means en coseno de similaridad:
    # cuando los vectores están normalizados, minimizar la distancia euclidiana
    # es equivalente a maximizar el coseno de similaridad entre vectores.
    # Esto es especialmente útil para datos textuales o de alta dimensionalidad.
    normalizer = Normalizer()
    X_normalized = normalizer.fit_transform(X)
    
    # Clustering con K-means usando coseno de similaridad
    print(f"\nPaso 3: Aplicando K-means con coseno de similaridad ({n_clusters} clusters)")
    print("La normalización L2 convierte K-means estándar en K-means con coseno de similaridad")
    
    # Primero evaluamos diferentes números de clusters usando el método del codo
    # Esto nos ayuda a verificar si el número de clusters elegido tiene sentido
    print("Evaluando número óptimo de clusters...")
    inertias = []
    silhouette_scores = []
    # Probamos desde 2 hasta 10 clusters (o menos si el dataset es muy pequeño)
    k_range = range(2, min(11, len(df_clustering)//10))
    
    # Cronómetro para el método del codo
    tiempo_inicio_codo = time.time()
    
    for k in k_range:
        kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_temp = kmeans_temp.fit_predict(X_normalized)
        inertias.append(kmeans_temp.inertia_)
    
    tiempo_codo = time.time() - tiempo_inicio_codo
    print(f"Tiempo método del codo: {tiempo_codo:.2f} segundos")
    
    # Cronómetro para silhouette scores
    tiempo_silhouette = 0
    if len(df_clustering) <= 100000:
        tiempo_inicio_silhouette = time.time()
        
        for k in k_range:
            kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels_temp = kmeans_temp.fit_predict(X_normalized)
            sil_score = silhouette_score(X_normalized, labels_temp)
            silhouette_scores.append(sil_score)
        
        tiempo_silhouette = time.time() - tiempo_inicio_silhouette
        print(f"Tiempo score de silueta: {tiempo_silhouette:.2f} segundos")
    
    # Ahora sí, aplicamos K-means con el número de clusters deseado
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_normalized)
    
    # Agregamos las etiquetas de cluster al dataframe original
    df_clustering['Cluster'] = cluster_labels
    
    print(f"Clustering completado")
    print(f"Distribución de clusters:")
    cluster_distribution = pd.Series(cluster_labels).value_counts().sort_index()
    for cluster_id, count in cluster_distribution.items():
        print(f"   Cluster {cluster_id}: {count:,} registros ({count/len(df_clustering)*100:.1f}%)")
    
    # Análisis descriptivo de los clusters encontrados
    print("\nPaso 4: Analizando características de los clusters")
    print("="*80)
    
    # Función auxiliar para interpretar cada cluster
    def analizar_cluster_detallado(df, cluster_id, numeric_cols, categorical_cols):
        """
        Analiza en detalle las características de un cluster específico
        """
        cluster_data = df[df['Cluster'] == cluster_id]
        n_registros = len(cluster_data)
        porcentaje = (n_registros / len(df)) * 100
        
        print(f"\n{'='*80}")
        print(f"CLUSTER {cluster_id}: {n_registros:,} registros ({porcentaje:.1f}% del total)")
        print(f"{'='*80}")
        
        # Variables numéricas: mostramos media y comparamos con la media global
        if numeric_cols:
            print("\n--- Variables Numéricas (Media vs Media Global) ---")
            for col in numeric_cols[:10]:  # Limitamos a 10 para no saturar
                try:
                    media_cluster = cluster_data[col].mean()
                    media_global = df[col].mean()
                    diferencia = media_cluster - media_global
                    porcentaje_dif = (diferencia / media_global * 100) if media_global != 0 else 0
                    
                    # Solo mostramos diferencias significativas (>5%)
                    if abs(porcentaje_dif) > 5:
                        simbolo = "↑" if diferencia > 0 else "↓"
                        print(f"  {col:40s}: {media_cluster:8.2f} {simbolo} ({porcentaje_dif:+.1f}%)")
                except:
                    pass
        
        # Variables categóricas: mostramos las distribuciones más características
        if categorical_cols:
            print("\n--- Variables Categóricas (Top 3 valores más frecuentes) ---")
            for col in categorical_cols[:10]:  # Limitamos a 10 para no saturar
                try:
                    top_values = cluster_data[col].value_counts(normalize=True).head(3)
                    if len(top_values) > 0:
                        print(f"\n  {col}:")
                        for value, freq in top_values.items():
                            print(f"    - {value}: {freq*100:.1f}%")
                except:
                    pass
        
        # Variables clave específicas del estudio de felicidad
        print("\n--- Indicadores Clave de Felicidad ---")
        variables_felicidad = [
            'SentimientoFelicidadGeneral',
            'SentimientoVidaGeneral',
            'SentimientoTrabajo',
            'SentimientoVidaFamiliar',
            'SentimientoVidaSocial',
            'SentimientoSituaciónEconómica'
        ]
        
        for col in variables_felicidad:
            if col in cluster_data.columns:
                try:
                    # Mostramos la moda (valor más frecuente) y su porcentaje
                    moda = cluster_data[col].mode()[0] if len(cluster_data[col].mode()) > 0 else "N/A"
                    freq_moda = (cluster_data[col] == moda).sum() / len(cluster_data) * 100
                    print(f"  {col:45s}: {moda} ({freq_moda:.1f}%)")
                except:
                    pass
    
    # Analizamos cada cluster en detalle
    for cluster_id in sorted(df_clustering['Cluster'].unique()):
        analizar_cluster_detallado(df_clustering, cluster_id, numeric_cols, categorical_cols)
    
    print(f"\n{'='*80}")
    print("FIN DEL ANÁLISIS DE CLUSTERS")
    print(f"{'='*80}\n")
    
    # Resumen comparativo rápido (el código original)
    # Veamos cómo se distribuye el sexo en cada cluster
    if 'Sexo' in df_clustering.columns:
        print("\nDistribución de Sexo por Cluster:")
        sex_distribution = df_clustering.groupby('Cluster')['Sexo'].value_counts(normalize=True).unstack().fillna(0)
        print(sex_distribution.round(3))
    
    # Y también la felicidad general, que es una de nuestras variables clave
    if 'SentimientoFelicidadGeneral' in df_clustering.columns:
        print("\nDistribución de Felicidad General por Cluster:")
        happiness_distribution = df_clustering.groupby('Cluster')['SentimientoFelicidadGeneral'].value_counts(normalize=True).unstack().fillna(0)
        print(happiness_distribution.round(3))
    
    # Mostramos promedios de las primeras variables numéricas por cluster
    if numeric_cols:
        print(f"\nEstadísticas promedio por cluster (primeras 5 variables):")
        cluster_means = df_clustering.groupby('Cluster')[numeric_cols[:5]].mean()
        print(cluster_means.round(2))
    
    # Visualización con t-SNE
    # t-SNE es una técnica de reducción de dimensionalidad que nos permite 
    # visualizar los clusters en 2D, aunque nuestros datos tengan muchas dimensiones
    print(f"\nPaso 5: Generando visualización con t-SNE")
    print(f"Procesando {len(df_clustering):,} registros...")
    
    # Ajustamos la perplexidad según el tamaño del dataset
    # Perplexity básicamente controla cuántos vecinos cercanos considera el algoritmo
    perplexity = min(30, max(5, len(df_clustering)//3))
    print(f"Usando perplexity: {perplexity}")
    
    try:
        # Cronómetro para t-SNE
        tiempo_inicio_tsne = time.time()
        
        # t-SNE puede tardar un rato, especialmente con muchos datos
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000, verbose=1)
        X_tsne = tsne.fit_transform(X_normalized)
        
        tiempo_tsne = time.time() - tiempo_inicio_tsne
        print(f"Tiempo t-SNE: {tiempo_tsne:.2f} segundos")
        
        # Convertimos los resultados a un dataframe para facilitar el plotting
        df_tsne = pd.DataFrame(X_tsne, columns=['Componente_1', 'Componente_2'])
        df_tsne['Cluster'] = cluster_labels
        
        # Calculamos las posiciones de los centroides en el espacio t-SNE
        # Los centroides son simplemente el promedio de las posiciones de cada cluster
        centroides_tsne = df_tsne.groupby('Cluster')[['Componente_1', 'Componente_2']].mean()
        
        # Calculamos el tiempo total de ejecución hasta este punto
        tiempo_total = time.time() - tiempo_inicio_total
        
        # Creamos una figura con 4 subplots para mostrar diferentes aspectos del análisis
        plt.figure(figsize=(15, 10))
        
        # Plot principal: visualización t-SNE de los clusters
        plt.subplot(2, 2, 1)
        scatter = plt.scatter(df_tsne['Componente_1'], df_tsne['Componente_2'], 
                            c=df_tsne['Cluster'], cmap='viridis', alpha=0.7, s=50)
        
        # Marcamos los centroides con una X del mismo color que su cluster
        colores_centroides = plt.cm.viridis(centroides_tsne.index / (N_CLUSTERS - 1))
        plt.scatter(centroides_tsne['Componente_1'], centroides_tsne['Componente_2'], 
                   marker='X', s=300, c=colores_centroides, edgecolors='black', linewidths=2, 
                   label='Centroides', zorder=5)
        
        plt.title(f'K-means con Coseno de Similaridad (t-SNE)\n({len(df_clustering):,} registros de {df_original_size:,} originales)', fontsize=12)
        plt.xlabel('Componente t-SNE 1')
        plt.ylabel('Componente t-SNE 2')
        plt.legend()
        plt.grid(True, alpha=0.3)
        # Añadimos el tiempo de t-SNE como texto pequeño en la esquina
        plt.text(0.02, 0.98, f't-SNE: {tiempo_tsne:.1f}s', 
                transform=plt.gca().transAxes, fontsize=8, 
                verticalalignment='top', alpha=0.7)
        
        # Método del codo: ayuda a identificar el número óptimo de clusters
        if len(inertias) > 1:
            plt.subplot(2, 2, 2)
            plt.plot(k_range, inertias, 'bo-')
            plt.xlabel('Número de Clusters')
            plt.ylabel('Inercia')
            plt.title('Método del Codo (Coseno de Similaridad)')
            plt.grid(True, alpha=0.3)
            # Tiempo del método del codo
            plt.text(0.02, 0.98, f'Tiempo: {tiempo_codo:.1f}s', 
                    transform=plt.gca().transAxes, fontsize=8, 
                    verticalalignment='top', alpha=0.7)
        
        # Score de silueta si lo calculamos
        if silhouette_scores:
            plt.subplot(2, 2, 3)
            plt.plot(k_range, silhouette_scores, 'ro-')
            plt.xlabel('Número de Clusters')
            plt.ylabel('Score de Silueta')
            plt.title('Score de Silueta')
            plt.grid(True, alpha=0.3)
            # Tiempo del score de silueta
            plt.text(0.02, 0.98, f'Tiempo: {tiempo_silhouette:.1f}s', 
                    transform=plt.gca().transAxes, fontsize=8, 
                    verticalalignment='top', alpha=0.7)
        
        # Distribución del tamaño de los clusters
        plt.subplot(2, 2, 4)
        cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
        plt.bar(cluster_counts.index, cluster_counts.values, color='skyblue', alpha=0.7)
        plt.xlabel('Cluster')
        plt.ylabel('Número de Registros')
        plt.title('Distribución de Clusters')
        plt.grid(True, alpha=0.3)
        # Tiempo total en este gráfico
        plt.text(0.02, 0.98, f'Total: {tiempo_total:.1f}s', 
                transform=plt.gca().transAxes, fontsize=8, 
                verticalalignment='top', alpha=0.7)
        
        plt.tight_layout()
        
        # Guardamos la figura con un nombre descriptivo
        filename = f"clustering_completo_{len(df_clustering)}_registros.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Visualización guardada: {filename}")
        
        # Solo mostramos la interfaz gráfica si el usuario lo solicita
        if mostrar_graficos:
            plt.show()
        else:
            plt.close()  # Liberamos la memoria si no vamos a mostrar
        
    except Exception as e:
        print(f"Error al generar visualización t-SNE: {e}")
        print("Intenta reducir max_samples o verifica la calidad de los datos")
    
    # Guardado de resultados
    print(f"\nGuardando resultados del análisis")
    
    # Dataset con las etiquetas de cluster asignadas
    output_filename = f"dataset_con_clusters_{len(df_clustering)}_registros.csv"
    df_clustering.to_csv(output_filename, index=False)
    print(f"Dataset con clusters guardado: {output_filename}")
    
    # También guardamos un resumen en texto plano con las estadísticas principales
    summary_filename = f"resumen_clustering_{len(df_clustering)}_registros.txt"
    with open(summary_filename, 'w', encoding='utf-8') as f:
        f.write("RESUMEN DEL ANÁLISIS K-MEANS CON COSENO DE SIMILARIDAD\n")
        f.write("="*60 + "\n\n")
        f.write(f"Método: K-means con normalización L2 (coseno de similaridad)\n\n")
        f.write(f"Dataset original: {filepath}\n")
        f.write(f"Registros originales: {df_original_size:,}\n")
        f.write(f"Registros analizados: {len(df_clustering):,}\n")
        f.write(f"Porcentaje de muestra: {(len(df_clustering)/df_original_size)*100:.1f}%\n")
        f.write(f"Número de clusters: {n_clusters}\n")
        f.write(f"Características utilizadas: {len(available_cols)}\n\n")
        
        f.write("DISTRIBUCIÓN DE CLUSTERS:\n")
        f.write("-" * 60 + "\n")
        for cluster_id, count in cluster_distribution.items():
            f.write(f"Cluster {cluster_id}: {count:,} registros ({count/len(df_clustering)*100:.1f}%)\n")
        
        # Agregamos interpretación de cada cluster al archivo
        f.write("\n\n" + "="*60 + "\n")
        f.write("INTERPRETACIÓN DE CLUSTERS\n")
        f.write("="*60 + "\n")
        
        for cluster_id in sorted(df_clustering['Cluster'].unique()):
            cluster_data = df_clustering[df_clustering['Cluster'] == cluster_id]
            n_registros = len(cluster_data)
            porcentaje = (n_registros / len(df_clustering)) * 100
            
            f.write(f"\n{'='*60}\n")
            f.write(f"CLUSTER {cluster_id}: {n_registros:,} registros ({porcentaje:.1f}%)\n")
            f.write(f"{'='*60}\n")
            
            # Variables numéricas destacadas
            f.write("\nCaracterísticas Numéricas Distintivas (diferencia >5% vs promedio):\n")
            f.write("-" * 60 + "\n")
            diferencias_encontradas = False
            for col in numeric_cols[:15]:
                try:
                    media_cluster = cluster_data[col].mean()
                    media_global = df_clustering[col].mean()
                    diferencia = media_cluster - media_global
                    porcentaje_dif = (diferencia / media_global * 100) if media_global != 0 else 0
                    
                    if abs(porcentaje_dif) > 5:
                        simbolo = "↑" if diferencia > 0 else "↓"
                        f.write(f"  {col:40s}: {media_cluster:8.2f} {simbolo} ({porcentaje_dif:+.1f}%)\n")
                        diferencias_encontradas = True
                except:
                    pass
            
            if not diferencias_encontradas:
                f.write("  (No se encontraron diferencias significativas)\n")
            
            # Indicadores de felicidad
            f.write("\nIndicadores de Felicidad y Bienestar:\n")
            f.write("-" * 60 + "\n")
            variables_felicidad = [
                'SentimientoFelicidadGeneral',
                'SentimientoVidaGeneral',
                'SentimientoTrabajo',
                'SentimientoVidaFamiliar',
                'SentimientoVidaSocial',
                'SentimientoSituaciónEconómica'
            ]
            
            for col in variables_felicidad:
                if col in cluster_data.columns:
                    try:
                        valor_counts = cluster_data[col].value_counts(normalize=True)
                        if len(valor_counts) > 0:
                            moda = valor_counts.index[0]
                            freq_moda = valor_counts.iloc[0] * 100
                            f.write(f"  {col:45s}: {moda} ({freq_moda:.1f}%)\n")
                    except:
                        pass
            
            # Características demográficas
            f.write("\nCaracterísticas Demográficas:\n")
            f.write("-" * 60 + "\n")
            demo_vars = ['Sexo', 'Edad', 'TrabajoAlMenos1Hora']
            for col in demo_vars:
                if col in cluster_data.columns:
                    try:
                        if col == 'Edad':
                            media_edad = cluster_data[col].mean()
                            f.write(f"  Edad promedio: {media_edad:.1f} años\n")
                        else:
                            top_value = cluster_data[col].value_counts(normalize=True).head(1)
                            if len(top_value) > 0:
                                valor = top_value.index[0]
                                freq = top_value.iloc[0] * 100
                                f.write(f"  {col}: {valor} ({freq:.1f}%)\n")
                    except:
                        pass
    
    print(f"Resumen guardado: {summary_filename}")
    
    # Calculamos el tiempo total final
    tiempo_total_final = time.time() - tiempo_inicio_total
    
    print("\n" + "="*80)
    print("ANÁLISIS COMPLETADO")
    print(f"Se procesaron {len(df_clustering):,} de {df_original_size:,} registros")
    print(f"{n_clusters} clusters identificados")
    print(f"Archivos generados: {filename}, {output_filename}, {summary_filename}")
    print(f"Tiempo total de ejecución: {tiempo_total_final:.2f} segundos")
    print("="*80)


# Ejecución principal del script
if __name__ == '__main__':
    # Parámetros del análisis
    DATASET_PATH = "dataset_final.csv"  
    N_CLUSTERS = 4      # Número de grupos identificados en el análisis exploratorio inicial
    
    # Configuración de experimentos múltiples
    # Si EJECUTAR_MULTIPLES_ITERACIONES es True, el script ejecutará varias pruebas
    # con diferentes tamaños de muestra para comparar tiempos de ejecución
    EJECUTAR_MULTIPLES_ITERACIONES = True
    MOSTRAR_GRAFICOS = False
    
    # Lista de tamaños de muestra a probar (solo se usa si EJECUTAR_MULTIPLES_ITERACIONES=True)
    TAMANOS_MUESTRA = [500, 1000, 2000, 5000, 10000, 20000, 30000, 50000, 60000, 68000]
    
    # Detectar el entorno de Python actual
    import sys
    import os
    
    entorno = "base"
    
    # Primero intentamos detectar conda
    if 'CONDA_DEFAULT_ENV' in os.environ:
        entorno = os.environ['CONDA_DEFAULT_ENV']
    # Si no, revisamos si es un virtualenv
    elif hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        entorno_path = sys.prefix
        entorno = os.path.basename(entorno_path)
    
    print("Por Aether - Análisis de Nivel de Felicidad según Actividades en México")
    print("Iniciando análisis de clustering con dataset completo")
    print(f"Dataset: {DATASET_PATH}")
    print(f"Número de clusters: {N_CLUSTERS}")
    print(f"Entorno Python: {entorno}")
    print()
    
    if EJECUTAR_MULTIPLES_ITERACIONES:
        # Modo experimento: ejecutar múltiples iteraciones con diferentes tamaños de muestra
        print("="*80)
        print("MODO EXPERIMENTO: MÚLTIPLES ITERACIONES")
        print(f"Ejecutando {len(TAMANOS_MUESTRA)} iteraciones con diferentes tamaños de muestra")
        print(f"Tamaños a probar: {TAMANOS_MUESTRA}")
        print(f"Mostrar gráficos: {'Sí' if MOSTRAR_GRAFICOS else 'No (solo guardar imágenes)'}")
        print("="*80)
        print()
        
        tiempo_inicio_experimento = time.time()
        
        for i, max_samples in enumerate(TAMANOS_MUESTRA, 1):
            print(f"\n{'='*80}")
            print(f"ITERACIÓN {i}/{len(TAMANOS_MUESTRA)} - MAX_SAMPLES = {max_samples:,}")
            print(f"{'='*80}\n")
            
            ejecutar_analisis_clustering_completo(
                filepath=DATASET_PATH,
                max_samples=max_samples, 
                n_clusters=N_CLUSTERS,
                mostrar_graficos=MOSTRAR_GRAFICOS
            )
            
            print(f"\n{'='*80}")
            print(f"ITERACIÓN {i}/{len(TAMANOS_MUESTRA)} COMPLETADA")
            print(f"{'='*80}\n")
        
        tiempo_total_experimento = time.time() - tiempo_inicio_experimento
        
        print("\n" + "="*80)
        print("EXPERIMENTO COMPLETO")
        print(f"Se ejecutaron {len(TAMANOS_MUESTRA)} iteraciones")
        print(f"Tiempo total del experimento: {tiempo_total_experimento:.2f} segundos")
        print(f"Tiempo promedio por iteración: {tiempo_total_experimento/len(TAMANOS_MUESTRA):.2f} segundos")
        print("="*80)
        
    else:
        # Modo estándar: una sola ejecución
        MAX_SAMPLES = 5000  # Límite para mantener t-SNE en un tiempo razonable
        
        print(f"Máximo de muestras para t-SNE: {MAX_SAMPLES:,}")
        print(f"Mostrar gráficos: {'Sí' if MOSTRAR_GRAFICOS else 'No (solo guardar imágenes)'}")
        print()
        
        ejecutar_analisis_clustering_completo(
            filepath=DATASET_PATH,
            max_samples=MAX_SAMPLES, 
            n_clusters=N_CLUSTERS,
            mostrar_graficos=MOSTRAR_GRAFICOS
        )
    
# Autor: Aether
# Este script forma parte del análisis de nivel de felicidad según actividades en México