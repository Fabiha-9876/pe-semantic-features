#!/usr/bin/env python3
"""
ML Classifier for PE Malware Analysis

This script validates the semantic feature extraction by:
1. Training multiple ML classifiers
2. Comparing feature importance across categories
3. Generating analysis charts

Since all samples are malware, we use:
- Clustering to identify malware families
- Binary classification using high-entropy (packed) vs normal
- Feature importance analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Feature categories for analysis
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


def load_and_prepare_data(csv_path):
    """Load features and prepare for ML."""
    print("Loading data...")
    df = pd.read_csv(csv_path)

    # Get all feature columns (exclude metadata)
    metadata_cols = ['filename', 'filepath', 'filesize', 'parse_error']
    feature_cols = [c for c in df.columns if c not in metadata_cols]

    # Convert boolean columns to int
    for col in feature_cols:
        if df[col].dtype == 'bool' or df[col].dtype == 'object':
            df[col] = df[col].astype(int)

    # Handle any remaining NaN values
    df[feature_cols] = df[feature_cols].fillna(0)

    print(f"Loaded {len(df)} samples with {len(feature_cols)} features")
    return df, feature_cols


def create_labels(df):
    """
    Create meaningful labels for classification.

    Label strategies:
    1. Packed vs Non-packed (based on entropy)
    2. Suspicious vs Less suspicious (based on import patterns)
    """
    # Strategy 1: High entropy = likely packed/encrypted
    df['is_packed'] = (df['file_entropy'] > 7.0).astype(int)

    # Strategy 2: Has suspicious characteristics
    df['is_suspicious'] = (
        (df['has_suspicious_imports'] == 1) |
        (df['num_executable_writable'] > 0) |
        (df['entry_point_in_last_section'] == 1) |
        (df['has_overlay'] == 1)
    ).astype(int)

    # Strategy 3: Combined risk score
    df['risk_level'] = (
        df['is_packed'].astype(int) +
        df['has_suspicious_imports'].astype(int) +
        (df['num_executable_writable'] > 0).astype(int) +
        df['entry_point_in_last_section'].astype(int) +
        (df['security_score'] < 2).astype(int)
    )
    df['high_risk'] = (df['risk_level'] >= 2).astype(int)

    print(f"\nLabel distribution:")
    print(f"  Packed (entropy > 7.0): {df['is_packed'].sum()}/{len(df)} ({100*df['is_packed'].mean():.1f}%)")
    print(f"  Suspicious behavior: {df['is_suspicious'].sum()}/{len(df)} ({100*df['is_suspicious'].mean():.1f}%)")
    print(f"  High risk: {df['high_risk'].sum()}/{len(df)} ({100*df['high_risk'].mean():.1f}%)")

    return df


def train_classifiers(X_train, X_test, y_train, y_test):
    """Train multiple classifiers and compare performance."""

    classifiers = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'SVM (RBF)': SVC(kernel='rbf', probability=True, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }

    results = {}

    print("\n" + "="*60)
    print("CLASSIFIER COMPARISON")
    print("="*60)

    for name, clf in classifiers.items():
        print(f"\nTraining {name}...")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1] if hasattr(clf, 'predict_proba') else None

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        # Cross-validation score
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

        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    return results


def get_feature_importance(model, feature_names, top_n=20):
    """Extract feature importance from trained model."""
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
    else:
        return None, None

    indices = np.argsort(importance)[-top_n:]
    return [feature_names[i] for i in indices], importance[indices]


def plot_classifier_comparison(results, save_path='classifier_comparison.png'):
    """Create comparison chart of classifier performance."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Metrics comparison bar chart
    ax1 = axes[0, 0]
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(results))
    width = 0.2

    for i, metric in enumerate(metrics):
        values = [results[name][metric] for name in results]
        ax1.bar(x + i*width, values, width, label=metric.capitalize())

    ax1.set_xlabel('Classifier')
    ax1.set_ylabel('Score')
    ax1.set_title('Classifier Performance Metrics')
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(list(results.keys()), rotation=45, ha='right')
    ax1.legend()
    ax1.set_ylim(0, 1.1)
    ax1.grid(axis='y', alpha=0.3)

    # Cross-validation scores with error bars
    ax2 = axes[0, 1]
    names = list(results.keys())
    cv_means = [results[name]['cv_mean'] for name in names]
    cv_stds = [results[name]['cv_std'] for name in names]

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(names)))
    bars = ax2.bar(names, cv_means, yerr=cv_stds, capsize=5, color=colors)
    ax2.set_xlabel('Classifier')
    ax2.set_ylabel('CV Accuracy')
    ax2.set_title('Cross-Validation Scores (5-fold)')
    ax2.set_xticklabels(names, rotation=45, ha='right')
    ax2.set_ylim(0, 1.1)
    ax2.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar, mean in zip(bars, cv_means):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{mean:.3f}', ha='center', va='bottom', fontsize=9)

    # F1 Score comparison
    ax3 = axes[1, 0]
    f1_scores = [results[name]['f1'] for name in names]
    colors = ['green' if f >= 0.8 else 'orange' if f >= 0.6 else 'red' for f in f1_scores]
    bars = ax3.barh(names, f1_scores, color=colors)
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

    table_data = []
    for name in names:
        table_data.append([
            name,
            f"{results[name]['accuracy']:.3f}",
            f"{results[name]['precision']:.3f}",
            f"{results[name]['recall']:.3f}",
            f"{results[name]['f1']:.3f}",
            f"{results[name]['cv_mean']:.3f}"
        ])

    table = ax4.table(
        cellText=table_data,
        colLabels=['Classifier', 'Accuracy', 'Precision', 'Recall', 'F1', 'CV Mean'],
        cellLoc='center',
        loc='center',
        colWidths=[0.3, 0.14, 0.14, 0.14, 0.14, 0.14]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    ax4.set_title('Performance Summary', pad=20)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved classifier comparison to {save_path}")
    return fig


def plot_feature_importance(model, feature_names, save_path='feature_importance.png'):
    """Plot feature importance analysis."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Top 20 features
    ax1 = axes[0]
    features, importance = get_feature_importance(model, feature_names, top_n=20)
    if features:
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(features)))
        ax1.barh(features, importance, color=colors)
        ax1.set_xlabel('Importance')
        ax1.set_title('Top 20 Most Important Features')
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
        ax2.set_title('Feature Importance by Semantic Category')
        ax2.grid(axis='x', alpha=0.3)

        for bar, val in zip(bars, values):
            ax2.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved feature importance to {save_path}")
    return fig


def plot_feature_distributions(df, save_path='feature_distributions.png'):
    """Plot distribution of key features."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))

    key_features = [
        ('file_entropy', 'File Entropy Distribution'),
        ('num_imports', 'Number of Imports'),
        ('security_score', 'Security Score'),
        ('number_of_sections', 'Number of Sections'),
        ('num_executable_writable', 'RWX Sections'),
        ('overlay_size', 'Overlay Size (bytes)'),
        ('code_to_data_ratio', 'Code/Data Ratio'),
        ('import_density', 'Import Density'),
        ('avg_section_entropy', 'Avg Section Entropy')
    ]

    for ax, (feature, title) in zip(axes.flat, key_features):
        data = df[feature].dropna()

        # Use log scale for highly skewed distributions
        if feature in ['overlay_size', 'num_imports', 'code_to_data_ratio']:
            data = data[data > 0]
            if len(data) > 0:
                ax.hist(np.log1p(data), bins=30, edgecolor='black', alpha=0.7, color='steelblue')
                ax.set_xlabel(f'log({feature})')
        else:
            ax.hist(data, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
            ax.set_xlabel(feature)

        ax.set_ylabel('Count')
        ax.set_title(title)
        ax.grid(axis='y', alpha=0.3)

        # Add statistics
        stats_text = f'μ={data.mean():.2f}\nσ={data.std():.2f}'
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                verticalalignment='top', horizontalalignment='right',
                fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved feature distributions to {save_path}")
    return fig


def plot_correlation_matrix(df, feature_cols, save_path='correlation_matrix.png'):
    """Plot correlation matrix of features."""
    # Select subset of important features for readability
    important_features = [
        'file_entropy', 'num_imports', 'security_score', 'number_of_sections',
        'has_aslr', 'has_dep', 'has_suspicious_imports', 'has_network_apis',
        'num_executable_writable', 'has_overlay', 'entry_point_in_last_section',
        'avg_section_entropy', 'code_to_data_ratio', 'import_density'
    ]

    available_features = [f for f in important_features if f in df.columns]

    fig, ax = plt.subplots(figsize=(12, 10))

    corr_matrix = df[available_features].corr()

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax,
                cbar_kws={'shrink': 0.8})

    ax.set_title('Feature Correlation Matrix (Key Features)', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved correlation matrix to {save_path}")
    return fig


def plot_pca_clusters(X_scaled, labels, save_path='pca_clusters.png'):
    """Perform PCA and visualize clusters."""
    # PCA for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Plot by label
    ax1 = axes[0]
    scatter = ax1.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='RdYlGn_r',
                         alpha=0.6, edgecolors='white', linewidth=0.5)
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    ax1.set_title('PCA Visualization - High Risk vs Low Risk')
    plt.colorbar(scatter, ax=ax1, label='Risk Level')
    ax1.grid(alpha=0.3)

    # K-means clustering
    ax2 = axes[1]
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    scatter = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='Set1',
                         alpha=0.6, edgecolors='white', linewidth=0.5)

    # Plot cluster centers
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
    print(f"Saved PCA clusters to {save_path}")
    return fig


def plot_confusion_matrices(results, y_test, save_path='confusion_matrices.png'):
    """Plot confusion matrices for all classifiers."""
    n_classifiers = len(results)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (name, data) in enumerate(results.items()):
        if idx >= len(axes):
            break

        cm = confusion_matrix(y_test, data['y_pred'])

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['Low Risk', 'High Risk'],
                   yticklabels=['Low Risk', 'High Risk'])
        axes[idx].set_title(f'{name}\nAccuracy: {data["accuracy"]:.3f}')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')

    # Hide unused subplots
    for idx in range(len(results), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved confusion matrices to {save_path}")
    return fig


def generate_analysis_report(df, results, feature_cols):
    """Generate a text summary report."""
    print("\n" + "="*60)
    print("ANALYSIS REPORT")
    print("="*60)

    print("\n1. DATASET SUMMARY")
    print(f"   Total samples: {len(df)}")
    print(f"   Total features: {len(feature_cols)}")
    print(f"   Feature categories: {len(FEATURE_CATEGORIES)}")

    print("\n2. SAMPLE CHARACTERISTICS")
    print(f"   High entropy (packed): {df['is_packed'].sum()} ({100*df['is_packed'].mean():.1f}%)")
    print(f"   Has suspicious imports: {df['has_suspicious_imports'].sum()} ({100*df['has_suspicious_imports'].mean():.1f}%)")
    print(f"   Has RWX sections: {(df['num_executable_writable'] > 0).sum()} ({100*(df['num_executable_writable'] > 0).mean():.1f}%)")
    print(f"   Has overlay: {df['has_overlay'].sum()} ({100*df['has_overlay'].mean():.1f}%)")
    print(f"   ASLR enabled: {df['has_aslr'].sum()} ({100*df['has_aslr'].mean():.1f}%)")
    print(f"   DEP enabled: {df['has_dep'].sum()} ({100*df['has_dep'].mean():.1f}%)")

    print("\n3. BEST CLASSIFIER")
    best_clf = max(results.items(), key=lambda x: x[1]['f1'])
    print(f"   Name: {best_clf[0]}")
    print(f"   F1 Score: {best_clf[1]['f1']:.4f}")
    print(f"   Accuracy: {best_clf[1]['accuracy']:.4f}")
    print(f"   CV Score: {best_clf[1]['cv_mean']:.4f} (+/- {best_clf[1]['cv_std']*2:.4f})")

    print("\n4. FEATURE IMPORTANCE (Top 10)")
    if hasattr(best_clf[1]['model'], 'feature_importances_'):
        importance = best_clf[1]['model'].feature_importances_
        indices = np.argsort(importance)[-10:][::-1]
        for i, idx in enumerate(indices, 1):
            print(f"   {i}. {feature_cols[idx]}: {importance[idx]:.4f}")

    print("\n" + "="*60)


def main():
    """Main execution function."""
    print("="*60)
    print("ML CLASSIFIER FOR PE MALWARE ANALYSIS")
    print("="*60)

    # Load data
    csv_path = 'features_output.csv'
    df, feature_cols = load_and_prepare_data(csv_path)

    # Create labels
    df = create_labels(df)

    # Prepare features and labels
    X = df[feature_cols].values
    y = df['high_risk'].values  # Binary classification

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    print(f"Class balance - Train: {y_train.mean():.2%} positive, Test: {y_test.mean():.2%} positive")

    # Train classifiers
    results = train_classifiers(X_train, X_test, y_train, y_test)

    # Generate all plots
    print("\n" + "="*60)
    print("GENERATING VISUALIZATION CHARTS")
    print("="*60)

    # 1. Classifier comparison
    plot_classifier_comparison(results)

    # 2. Feature importance (using Gradient Boosting to match paper's Table XII)
    plot_feature_importance(results['Gradient Boosting']['model'], feature_cols)

    # 3. Feature distributions
    plot_feature_distributions(df)

    # 4. Correlation matrix
    plot_correlation_matrix(df, feature_cols)

    # 5. PCA and clustering
    plot_pca_clusters(X_scaled, y)

    # 6. Confusion matrices
    plot_confusion_matrices(results, y_test)

    # Generate report
    generate_analysis_report(df, results, feature_cols)

    print("\n" + "="*60)
    print("ALL CHARTS GENERATED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("  - classifier_comparison.png")
    print("  - feature_importance.png")
    print("  - feature_distributions.png")
    print("  - correlation_matrix.png")
    print("  - pca_clusters.png")
    print("  - confusion_matrices.png")


if __name__ == "__main__":
    main()
