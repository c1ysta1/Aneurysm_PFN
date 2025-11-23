import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
import numpy as np
def setup_plotting():
    plt.rcParams['font.sans-serif'] = ['Times New Roman']
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 600
def load_and_preprocess_data(file_path):
    print(f'Loading data from: {file_path}')
    df = pd.read_excel(file_path)
    print(f'Successfully read data, {df.shape[0]} rows, {df.shape[1]} columns')
    print(f'Data columns: {df.columns.tolist()}')
    if 'type' not in df.columns:
        print('"type" column not found in data, please check if the column name is correct')
        return None
    label_encoder = LabelEncoder()
    if df['type'].dtype == 'object':
        df['type'] = label_encoder.fit_transform(df['type'])
    return df
def prepare_features(df):
    exclude_cols = ['type', 'ID']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    X = df[feature_cols]
    y = df['type']
    print(f'Feature columns: {feature_cols}')
    return X, y, feature_cols
def create_clustered_heatmap(df, output_dir):
    exclude_cols_corr = ['ID', 'type']
    feature_cols_corr = [col for col in df.columns if col not in exclude_cols_corr]
    combined_df = df[feature_cols_corr]
    corr_matrix = combined_df.corr()
    kmeans = KMeans(n_clusters=5, random_state=42)
    clusters = kmeans.fit_predict(corr_matrix)
    sorted_indices = np.argsort(clusters)
    corr_sorted = corr_matrix.iloc[sorted_indices, sorted_indices]
    clustermap_kws = {
        'row_cluster': True,  
        'col_cluster': True,
        'cmap': 'coolwarm',
        'square': True,
        'linewidths': .5,
        'method': 'ward',
        'metric': 'euclidean',
        'figsize': (14, 12),  
        'cbar_kws': {'label': 'Pearson Correlation Coefficient'}  
    }
    g = sns.clustermap(corr_sorted, **clustermap_kws)
    ax_heatmap = g.ax_heatmap
    for i in range(corr_sorted.shape[0]):
        for j in range(i):  
            ax_heatmap.text(j+0.5, i+0.5, '', ha='center', va='center')
            rect = plt.Rectangle((j, i), 1, 1, facecolor='white', edgecolor='none')
            ax_heatmap.add_patch(rect)
    g.figure.suptitle('Clustered Correlation Heatmap (Excluding Type Column)', fontsize=15, y=1.02)
    plt.setp(g.ax_heatmap.get_xticklabels(), visible=False)
    n_rows = corr_sorted.shape[0]
    y_ticks = np.arange(n_rows)
    y_labels = [corr_sorted.index[i] for i in y_ticks]
    ax_heatmap.set_yticks(y_ticks)
    ax_heatmap.set_yticklabels(y_labels, rotation=0, fontsize=4, visible=True)
    plt.subplots_adjust(right=0.95, left=0.25, bottom=0.15, top=0.95)
    heatmap_path = os.path.join(output_dir, 'cluster_correlation_heatmap.png')
    g.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    print(f'Heatmap saved to: {heatmap_path}')
    plt.close(g.figure)
    return corr_matrix
def analyze_feature_redundancy(df, X, y, feature_cols_corr):
    feature_corr = X.apply(lambda x: x.corr(y))
    if len(feature_cols_corr) > 0 and 'type' in feature_cols_corr:
        feature_only_cols = [col for col in feature_cols_corr if col != 'type']
        if len(feature_only_cols) > 0:
            redundant_threshold = 0.8
            corr_threshold = 0.05
            feature_corr_matrix = df[feature_only_cols].corr()
            upper = feature_corr_matrix.where(np.triu(np.ones(feature_corr_matrix.shape), k=1).astype(bool))
            to_drop = [column for column in upper.columns if any(upper[column] > redundant_threshold)]
            print(f'Features excluded based on redundancy threshold {redundant_threshold}: {to_drop}')
            final_features = [col for col in feature_only_cols if col not in to_drop]
            print(f'Final filtered feature list: {final_features}')
            return final_features
        else:
            print('Warning: No feature columns available for redundancy analysis')
    else:
        print('Warning: Unable to perform feature redundancy analysis, insufficient feature columns')
    return None
def create_feature_target_correlation_chart(feature_corr, output_dir):
    plt.figure(figsize=(8, 12))
    feature_corr_sorted = feature_corr.sort_values(ascending=True)  
    feature_corr_sorted.plot(kind='barh')  
    plt.title('Feature-Target Variable (Type) Correlation Bar Chart', pad=20)
    plt.xlabel('Correlation Coefficient', labelpad=10)
    plt.ylabel('Feature', labelpad=10)
    plt.yticks(rotation=0, fontsize=6)  
    plt.xlim(min(feature_corr_sorted) * 1.1, max(feature_corr_sorted) * 1.1)  
    for label in plt.gca().get_yticklabels():
        label.set_visible(True)
    plt.subplots_adjust(left=0.2, right=0.95, bottom=0.15, top=0.9)
    bar_chart_path = os.path.join(output_dir, 'feature_target_correlation.png')
    plt.savefig(bar_chart_path, dpi=300, bbox_inches='tight')
    print(f'Bar chart saved to: {bar_chart_path}')
    plt.close()
def create_scatter_matrix(df, feature_corr, label_encoder, output_dir):
    """创建散点矩阵图"""
    top_features = feature_corr.abs().sort_values(ascending=False).head(4).index
    df_top = df[list(top_features) + ['type']].copy()
    print(f'Top features for scatter matrix: {list(top_features)}')
    
    df_top = df_top.apply(lambda col: pd.to_numeric(col, errors='coerce'))
    if 'type' in df_top.columns:
        if not pd.api.types.is_numeric_dtype(df_top['type']):
            df_top['type'] = label_encoder.fit_transform(df_top['type'].astype(str))
        df_top = df_top[df_top['type'].notna()]
    
    df_top = df_top.dropna(axis=0, how='any').dropna(axis=1, how='any')
    df_top = df_top.drop(columns=df_top.columns[df_top.nunique() == 1], errors='ignore')
    
    non_numeric_cols = [col for col in df_top.columns if not pd.api.types.is_numeric_dtype(df_top[col])]
    if non_numeric_cols:
        print(f'Warning: Non-numeric columns deleted: {non_numeric_cols}')
        df_top = df_top.drop(columns=non_numeric_cols, errors='ignore')
    if len(df_top.columns) < 2:
        print('Warning: Scatter matrix generation failed, insufficient valid feature columns')
        plt.close()
        return
    df_top = df_top[np.isfinite(df_top).all(axis=1)]
    df_top = df_top.apply(lambda col: pd.to_numeric(col, errors='coerce'))
    df_top = df_top.replace([np.inf, -np.inf], np.nan)
    
    for col in df_top.columns:
        if not pd.api.types.is_numeric_dtype(df_top[col]):
            print(f'Warning: Column {col} is still not numeric type, attempting to convert using LabelEncoder')
            df_top[col] = label_encoder.fit_transform(df_top[col].astype(str))
    df_top = df_top.dropna(axis=0, how='any')
    non_numeric = [col for col in df_top.columns if not pd.api.types.is_numeric_dtype(df_top[col])]
    if non_numeric:
        print(f'Warning: The following columns are still not numeric type and will be deleted: {non_numeric}')
        df_top = df_top.drop(columns=non_numeric)
    print('\nData type check:')
    print(df_top.dtypes)
    print('\nData statistical summary:')
    print(df_top.describe())
    print('\nNon-finite value check:')
    print(df_top.isin([np.inf, -np.inf, np.nan]).sum())
    df_top = df_top[np.isfinite(df_top).all(axis=1)]
    print(f'\nScatter matrix data summary: {df_top.shape} rows x columns, data types: {df_top.dtypes.unique()}')
    if df_top.empty:
        print('Warning: Data frame is empty after data cleaning, unable to plot scatter matrix')
        plt.close()
        return
    if 'type' not in df_top.columns:
        print('Warning: Type column not included in data, unable to plot scatter matrix')
        plt.close()
        return
    if len(df_top.columns) >= 2:
        numeric_df = df_top.select_dtypes(include=['number']).copy()
        for col in numeric_df.columns:
            numeric_df[col] = pd.to_numeric(numeric_df[col], errors='coerce')
        numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)
        numeric_df = numeric_df.dropna()
        if 'type' in df_top.columns:
            numeric_df['type'] = pd.factorize(df_top.loc[numeric_df.index, 'type'])[0].astype(int)
            print('All values finite:', np.isfinite(numeric_df).all().all())
            print('Scatter matrix data type check:\n', numeric_df.dtypes)
            print('Scatter matrix missing value check:\n', numeric_df.isnull().sum())
            g = sns.pairplot(numeric_df, hue='type', palette='viridis', corner=True, diag_kind='hist')
            g.figure.subplots_adjust(left=0.1, right=0.9, bottom=0.1, top=0.9)
            for ax in g.axes.flat:
                if ax is not None:
                    ax.tick_params(axis='both', labelsize=6)
            print('Data distribution statistics:\n', numeric_df.describe())
            plt.suptitle('Feature and Target Variable Scatter Matrix', y=1.02, fontsize=14)
            scatter_path = os.path.join(output_dir, 'scatter_matrix.png')
            plt.savefig(scatter_path, dpi=300, bbox_inches='tight', pad_inches=0.5)
            print(f'Scatter matrix saved to: {scatter_path}')
            plt.close()
        else:
            print('Warning: Scatter matrix generation failed, insufficient features')

def main():
    setup_plotting()
    output_dir = 'output'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    print(f'Output directory: {os.path.abspath(output_dir)}')
    file_path = 'data.xlsx'
    df = load_and_preprocess_data(file_path)
    if df is None:
        print("Data loading failed. Please ensure 'data.xlsx' exists in the current directory.")
        sys.exit(1)
    X, y, feature_cols = prepare_features(df)
    corr_matrix = create_clustered_heatmap(df, output_dir)
    feature_corr = X.apply(lambda x: x.corr(y))
    create_feature_target_correlation_chart(feature_corr, output_dir)
    create_correlation_network(corr_matrix, feature_cols, output_dir)
    label_encoder = LabelEncoder()
    create_scatter_matrix(df, feature_corr, label_encoder, output_dir)
    print('Correlation analysis completed, all charts saved to output directory')
if __name__ == "__main__":
    main()