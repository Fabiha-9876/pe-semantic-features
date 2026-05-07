#!/usr/bin/env python3
"""
ML Classifier for PE Malware vs Benign Classification

This script extends the original classifier by:
1. Loading both malware and benign feature CSVs
2. Training malware-vs-benign classifiers (not just risk stratification)
3. Generating updated charts and metrics for the paper
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

FEATURE_CATEGORIES = {
    'Structure Integrity': [
        'dos_header_valid', 'pe_signature_valid', 'optional_header_magic',
        'number_of_sections', 'size_of_optional_header', 'timestamp',
        'checksum_valid', 'header_size_ratio'
    ],
    'Execution Context': [
        'machine_type', 'subsystem', 'entry_point', 'entry_point_section',
        'is_dll', 'is_driver'
    ],
    'Memory Layout': [
        'image_base', 'section_alignment', 'file_alignment', 'size_of_image',
        'size_of_headers', 'size_of_code', 'size_of_initialized_data',
        'size_of_uninitialized_data', 'base_of_code', 'alignment_ratio'
    ],
    'Security Posture': [
        'has_aslr', 'has_dep', 'has_seh', 'has_cfg', 'has_authenticode',
        'has_force_integrity', 'security_score', 'dll_characteristics_raw'
    ],
    'Code Characteristics': [
        'file_entropy', 'code_section_entropy', 'data_section_entropy',
        'max_section_entropy', 'avg_section_entropy', 'entropy_variance',
        'num_high_entropy_sections', 'num_executable_sections',
        'num_writable_sections', 'num_executable_writable',
        'section_name_anomaly', 'code_to_data_ratio'
    ],
    'Resource/Import': [
        'num_imports', 'num_import_dlls', 'has_suspicious_imports',
        'has_network_apis', 'has_crypto_apis', 'has_registry_apis',
        'has_process_apis', 'import_density'
    ],
    'Anomaly Indicators': [
        'has_overlay', 'overlay_size', 'has_tls', 'has_debug',
        'has_relocations', 'entry_point_in_last_section',
        'suspicious_section_count', 'resource_entropy'
    ]
}


def load_and_combine_data(malware_csv, benign_csv):
    """Load malware and benign CSVs, combine with labels."""
    print("Loading data...")

    df_malware = pd.read_csv(malware_csv)
    df_malware['label'] = 1  # malware = 1
    df_malware['label_name'] = 'malware'

    df_benign = pd.read_csv(benign_csv)
    df_benign['label'] = 0  # benign = 0
    df_benign['label_name'] = 'benign'

    print(f"  Malware samples: {len(df_malware)}")
    print(f"  Benign samples:  {len(df_benign)}")

    df = pd.concat([df_malware, df_benign], ignore_index=True)

    # Get feature columns
    metadata_cols = ['filename', 'filepath', 'filesize', 'parse_error', 'label', 'label_name']
    feature_cols = [c for c in df.columns if c not in metadata_cols]

    # Convert types and handle NaN
    for col in feature_cols:
        if df[col].dtype == 'bool' or df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
            except:
                df[col] = df[col].astype(str).map({'True': 1, 'False': 0}).fillna(0).astype(int)

    df[feature_cols] = df[feature_cols].fillna(0)

    print(f"  Total samples:   {len(df)}")
    print(f"  Features:        {len(feature_cols)}")

    return df, feature_cols


def train_classifiers(X_train, X_test, y_train, y_test):
    """Train multiple classifiers and compare."""
    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }

    results = {}

    print("\n" + "=" * 60)
    print("MALWARE vs BENIGN CLASSIFICATION")
    print("=" * 60)

    for name, clf in classifiers.items():
        print(f"\nTraining {name}...")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1] if hasattr(clf, 'predict_proba') else None

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='accuracy')

        results[name] = {
            'model': clf,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_prob': y_prob
        }

        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print(f"  CV Score:  {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    return results


def plot_classifier_comparison(results, save_path):
    """Create comparison chart."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    names = list(results.keys())

    # Metrics bar chart
    ax1 = axes[0, 0]
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(results))
    width = 0.2
    for i, metric in enumerate(metrics):
        values = [results[name][metric] for name in names]
        ax1.bar(x + i*width, values, width, label=metric.capitalize())
    ax1.set_xlabel('Classifier')
    ax1.set_ylabel('Score')
    ax1.set_title('Malware vs Benign - Classifier Performance')
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(names, rotation=45, ha='right')
    ax1.legend()
    ax1.set_ylim(0, 1.1)
    ax1.grid(axis='y', alpha=0.3)

    # CV scores
    ax2 = axes[0, 1]
    cv_means = [results[n]['cv_mean'] for n in names]
    cv_stds = [results[n]['cv_std'] for n in names]
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(names)))
    bars = ax2.bar(names, cv_means, yerr=cv_stds, capsize=5, color=colors)
    ax2.set_title('Cross-Validation Scores (5-fold)')
    ax2.set_xticklabels(names, rotation=45, ha='right')
    ax2.set_ylim(0, 1.1)
    ax2.grid(axis='y', alpha=0.3)
    for bar, mean in zip(bars, cv_means):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=9)

    # F1 Score comparison
    ax3 = axes[1, 0]
    f1_scores = [results[n]['f1'] for n in names]
    bar_colors = ['green' if f >= 0.8 else 'orange' if f >= 0.6 else 'red' for f in f1_scores]
    bars = ax3.barh(names, f1_scores, color=bar_colors)
    ax3.set_xlabel('F1 Score')
    ax3.set_title('F1 Score Comparison')
    ax3.set_xlim(0, 1)
    ax3.grid(axis='x', alpha=0.3)
    for bar, score in zip(bars, f1_scores):
        ax3.text(score + 0.02, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', va='center', fontsize=9)

    # Summary table
    ax4 = axes[1, 1]
    ax4.axis('off')
    table_data = [[n, f"{results[n]['accuracy']:.3f}", f"{results[n]['precision']:.3f}",
                    f"{results[n]['recall']:.3f}", f"{results[n]['f1']:.3f}",
                    f"{results[n]['cv_mean']:.3f}"] for n in names]
    table = ax4.table(cellText=table_data,
                      colLabels=['Classifier', 'Accuracy', 'Precision', 'Recall', 'F1', 'CV Mean'],
                      cellLoc='center', loc='center',
                      colWidths=[0.3, 0.14, 0.14, 0.14, 0.14, 0.14])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    ax4.set_title('Performance Summary', pad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")


def plot_feature_importance(model, feature_names, save_path):
    """Plot feature importance."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Top 20 features
    ax1 = axes[0]
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        indices = np.argsort(importance)[-20:]
        features = [feature_names[i] for i in indices]
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(features)))
        ax1.barh(features, importance[indices], color=colors)
        ax1.set_xlabel('Importance')
        ax1.set_title('Top 20 Most Important Features\n(Malware vs Benign)')
        ax1.grid(axis='x', alpha=0.3)

    # Category importance
    ax2 = axes[1]
    if hasattr(model, 'feature_importances_'):
        importance_full = model.feature_importances_
        category_importance = {}
        for category, cat_features in FEATURE_CATEGORIES.items():
            cat_indices = [i for i, f in enumerate(feature_names) if f in cat_features]
            if cat_indices:
                category_importance[category] = np.mean(importance_full[cat_indices])

        categories = list(category_importance.keys())
        values = list(category_importance.values())
        colors = plt.cm.Set2(np.linspace(0, 1, len(categories)))
        bars = ax2.barh(categories, values, color=colors)
        ax2.set_xlabel('Average Feature Importance')
        ax2.set_title('Feature Importance by Semantic Category\n(Malware vs Benign)')
        ax2.grid(axis='x', alpha=0.3)
        for bar, val in zip(bars, values):
            ax2.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")


def plot_confusion_matrices(results, y_test, save_path):
    """Plot confusion matrices."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes_flat = axes.flatten()

    for idx, (name, data) in enumerate(results.items()):
        if idx >= len(axes_flat):
            break
        cm = confusion_matrix(y_test, data['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes_flat[idx],
                    xticklabels=['Benign', 'Malware'],
                    yticklabels=['Benign', 'Malware'])
        axes_flat[idx].set_title(f'{name}\nAccuracy: {data["accuracy"]:.3f}')
        axes_flat[idx].set_xlabel('Predicted')
        axes_flat[idx].set_ylabel('Actual')

    for idx in range(len(results), len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")


def plot_pca_clusters(X_scaled, labels, save_path):
    """PCA visualization."""
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax1 = axes[0]
    colors = ['green' if l == 0 else 'red' for l in labels]
    ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.5, edgecolors='white', linewidth=0.5, s=20)
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    ax1.set_title('PCA - Malware (red) vs Benign (green)')
    ax1.grid(alpha=0.3)

    # K-means
    ax2 = axes[1]
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    scatter = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='Set1',
                          alpha=0.5, edgecolors='white', linewidth=0.5, s=20)
    centers_pca = pca.transform(kmeans.cluster_centers_)
    ax2.scatter(centers_pca[:, 0], centers_pca[:, 1], c='black', marker='X',
                s=200, edgecolors='white', linewidth=2, label='Cluster Centers')
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    ax2.set_title('K-Means Clustering (4 clusters)')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")


def plot_feature_distributions_comparison(df, save_path):
    """Compare feature distributions between malware and benign."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))

    key_features = [
        ('file_entropy', 'File Entropy'),
        ('num_imports', 'Number of Imports'),
        ('security_score', 'Security Score'),
        ('number_of_sections', 'Number of Sections'),
        ('num_executable_writable', 'RWX Sections'),
        ('has_suspicious_imports', 'Suspicious Imports'),
        ('code_to_data_ratio', 'Code/Data Ratio'),
        ('import_density', 'Import Density'),
        ('avg_section_entropy', 'Avg Section Entropy')
    ]

    for ax, (feature, title) in zip(axes.flat, key_features):
        malware_data = df[df['label'] == 1][feature].dropna()
        benign_data = df[df['label'] == 0][feature].dropna()

        if feature in ['num_imports', 'code_to_data_ratio', 'overlay_size']:
            malware_data = np.log1p(malware_data[malware_data >= 0])
            benign_data = np.log1p(benign_data[benign_data >= 0])
            xlabel = f'log({feature})'
        else:
            xlabel = feature

        ax.hist(benign_data, bins=25, alpha=0.6, color='green', label='Benign', edgecolor='black', linewidth=0.5)
        ax.hist(malware_data, bins=25, alpha=0.6, color='red', label='Malware', edgecolor='black', linewidth=0.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Count')
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")


def plot_correlation_matrix(df, feature_cols, save_path):
    """Plot correlation matrix."""
    important_features = [
        'file_entropy', 'num_imports', 'security_score', 'number_of_sections',
        'has_aslr', 'has_dep', 'has_suspicious_imports', 'has_network_apis',
        'num_executable_writable', 'has_overlay', 'entry_point_in_last_section',
        'avg_section_entropy', 'code_to_data_ratio', 'import_density'
    ]
    available = [f for f in important_features if f in df.columns]

    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df[available].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title('Feature Correlation Matrix (Key Features)', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")


def generate_report(df, results, feature_cols):
    """Print analysis report."""
    print("\n" + "=" * 60)
    print("MALWARE vs BENIGN ANALYSIS REPORT")
    print("=" * 60)

    n_malware = (df['label'] == 1).sum()
    n_benign = (df['label'] == 0).sum()

    print(f"\n1. DATASET")
    print(f"   Malware samples: {n_malware}")
    print(f"   Benign samples:  {n_benign}")
    print(f"   Total:           {len(df)}")
    print(f"   Features:        {len(feature_cols)}")

    print(f"\n2. BEST CLASSIFIER")
    best = max(results.items(), key=lambda x: x[1]['f1'])
    print(f"   Name:     {best[0]}")
    print(f"   Accuracy: {best[1]['accuracy']:.4f}")
    print(f"   F1:       {best[1]['f1']:.4f}")
    print(f"   CV:       {best[1]['cv_mean']:.4f} (+/- {best[1]['cv_std']*2:.4f})")

    print(f"\n3. ALL CLASSIFIERS")
    print(f"   {'Classifier':<25} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'CV':>6}")
    print(f"   {'-'*25} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*6}")
    for name, r in results.items():
        print(f"   {name:<25} {r['accuracy']:>6.4f} {r['precision']:>6.4f} "
              f"{r['recall']:>6.4f} {r['f1']:>6.4f} {r['cv_mean']:>6.4f}")

    print(f"\n4. TOP 10 FEATURES")
    gb_model = results.get('Gradient Boosting', {}).get('model')
    if gb_model and hasattr(gb_model, 'feature_importances_'):
        importance = gb_model.feature_importances_
        indices = np.argsort(importance)[-10:][::-1]
        for i, idx in enumerate(indices, 1):
            print(f"   {i:>2}. {feature_cols[idx]:<35} {importance[idx]:.4f}")

    print(f"\n5. CATEGORY IMPORTANCE")
    if gb_model and hasattr(gb_model, 'feature_importances_'):
        importance = gb_model.feature_importances_
        for category, cat_features in FEATURE_CATEGORIES.items():
            cat_indices = [i for i, f in enumerate(feature_cols) if f in cat_features]
            if cat_indices:
                avg_imp = np.mean(importance[cat_indices])
                print(f"   {category:<25} {avg_imp:.4f}")

    print("\n" + "=" * 60)


def main():
    print("=" * 60)
    print("ML CLASSIFIER - MALWARE vs BENIGN")
    print("=" * 60)

    script_dir = Path(__file__).parent

    malware_csv = script_dir / 'features_output.csv'
    benign_csv = script_dir / 'benign_features_output.csv'

    if not malware_csv.exists():
        # Try Output directory
        malware_csv = script_dir.parent / 'Output' / 'features_output.csv'

    if not benign_csv.exists():
        print(f"\nBenign features CSV not found at: {benign_csv}")
        print("Run these steps first:")
        print("  1. python3 benign_downloader.py")
        print("  2. python3 extract_all_features.py benign_samples benign_features_output.csv")
        return

    # Load combined data
    df, feature_cols = load_and_combine_data(str(malware_csv), str(benign_csv))

    # Prepare features and labels
    X = df[feature_cols].values
    y = df['label'].values

    # Split first, then scale (avoid data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Full-dataset scaling for PCA visualization only
    X_scaled = scaler.transform(X)

    print(f"\nTrain: {len(X_train)} | Test: {len(X_test)}")
    print(f"Train balance: {y_train.mean():.1%} malware | Test balance: {y_test.mean():.1%} malware")

    # Train
    results = train_classifiers(X_train, X_test, y_train, y_test)

    # Generate plots
    img_dir = script_dir.parent / 'Image'
    img_dir.mkdir(exist_ok=True)

    print("\n" + "=" * 60)
    print("GENERATING CHARTS")
    print("=" * 60)

    plot_classifier_comparison(results, str(img_dir / 'classifier_comparison.png'))
    plot_feature_importance(results['Gradient Boosting']['model'], feature_cols,
                           str(img_dir / 'feature_importance.png'))
    plot_confusion_matrices(results, y_test, str(img_dir / 'confusion_matrices.png'))
    plot_pca_clusters(X_scaled, y, str(img_dir / 'pca_clusters.png'))
    plot_feature_distributions_comparison(df, str(img_dir / 'feature_distributions.png'))
    plot_correlation_matrix(df, feature_cols, str(img_dir / 'correlation_matrix.png'))

    # Report
    generate_report(df, results, feature_cols)

    print("\nAll charts saved to:", img_dir)
    print("DONE!")


if __name__ == "__main__":
    main()
