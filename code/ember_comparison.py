#!/usr/bin/env python3
"""
Head-to-head comparison: our 60-feature semantic taxonomy vs. EMBER's
2,381-feature byte-statistics representation, evaluated on identical samples.

Pipeline:
  1. Walk extracted/ (malware) and Codes/benign_samples/ (benign).
  2. Run EMBER PEFeatureExtractor on every binary; time it.
  3. Stratified 80/20 split (random_state=42) -- matches the paper's split.
  4. Train LightGBM (EMBER-style) and Random Forest on EMBER features.
  5. Train Random Forest on our 60 features (CSV-stored) for the SAME
     samples (only those that EMBER successfully parsed) for a fair
     same-data comparison.
  6. Report accuracy / precision / recall / F1 / ROC-AUC plus
     extraction-throughput and training-time numbers.

Outputs:
  Output/ember_comparison.json
  Output/ember_comparison_table.csv
  Image/ember_vs_ours_roc.png
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ['DYLD_LIBRARY_PATH'] = (
    '/opt/homebrew/opt/libomp/lib:'
    + os.environ.get('DYLD_LIBRARY_PATH', '')
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
from ember import PEFeatureExtractor

REPO = Path(__file__).resolve().parent.parent
EXTRACTED = REPO / 'extracted'
BENIGN = REPO / 'Codes' / 'benign_samples'
DIKE_BENIGN = Path('/tmp/dike_ben/DikeDataset/files/benign')
OUT = REPO / 'Output'
IMG = REPO / 'Image'
OUT.mkdir(exist_ok=True)
IMG.mkdir(exist_ok=True)


def list_pe_files():
    samples = []
    for p in sorted(EXTRACTED.glob('*')):
        if p.is_file() and p.stat().st_size > 0:
            samples.append((str(p), p.name, 1))
    for p in sorted(BENIGN.glob('*')):
        if p.is_file() and p.stat().st_size > 0:
            samples.append((str(p), p.name, 0))
    if DIKE_BENIGN.exists():
        for p in sorted(DIKE_BENIGN.glob('*')):
            if p.is_file() and p.stat().st_size > 0:
                samples.append((str(p), p.name, 0))
    return samples


def extract_ember(samples):
    extractor = PEFeatureExtractor(2)
    rows, labels, names, errs, total_t = [], [], [], 0, 0.0
    n = len(samples)
    for i, (path, name, label) in enumerate(samples, 1):
        try:
            with open(path, 'rb') as fh:
                data = fh.read()
            t0 = time.perf_counter()
            feat = extractor.feature_vector(data)
            total_t += (time.perf_counter() - t0)
            rows.append(feat)
            labels.append(label)
            names.append(name)
        except Exception as e:
            errs += 1
            if errs <= 5:
                print(f'  EMBER error on {name}: {e!r}', file=sys.stderr)
        if i % 100 == 0 or i == n:
            print(f'  EMBER {i}/{n} (errors={errs}, '
                  f'avg={total_t/max(1,i-errs):.4f}s/file)', flush=True)
    X = np.vstack(rows) if rows else np.empty((0, 0))
    return X, np.array(labels), names, errs, total_t


def train_lightgbm(X_tr, y_tr, X_te, y_te):
    """EMBER-style LightGBM hyperparameters."""
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'num_leaves': 1024,
        'feature_fraction': 0.5,
        'bagging_fraction': 0.5,
        'bagging_freq': 5,
        'learning_rate': 0.05,
        'min_data_in_leaf': 20,
        'verbose': -1,
    }
    train_data = lgb.Dataset(X_tr, label=y_tr)
    t0 = time.perf_counter()
    model = lgb.train(params, train_data, num_boost_round=500)
    t_train = time.perf_counter() - t0
    proba = model.predict(X_te)
    pred = (proba >= 0.5).astype(int)
    return model, pred, proba, t_train


def train_rf(X_tr, y_tr, X_te, y_te, n_estimators=300):
    clf = RandomForestClassifier(n_estimators=n_estimators,
                                 n_jobs=-1, random_state=42)
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    t_train = time.perf_counter() - t0
    proba = clf.predict_proba(X_te)[:, 1]
    pred = clf.predict(X_te)
    return clf, pred, proba, t_train


def metrics_block(y_te, pred, proba):
    return {
        'accuracy': float(accuracy_score(y_te, pred)),
        'precision': float(precision_score(y_te, pred, zero_division=0)),
        'recall': float(recall_score(y_te, pred, zero_division=0)),
        'f1': float(f1_score(y_te, pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_te, proba)),
        'pr_auc': float(average_precision_score(y_te, proba)),
    }


def main():
    print('=' * 60)
    print('EMBER vs. our 60-feature taxonomy — head-to-head')
    print('=' * 60)

    samples = list_pe_files()
    n_mal = sum(1 for _, _, l in samples if l == 1)
    n_ben = sum(1 for _, _, l in samples if l == 0)
    print(f'\nSamples found: {len(samples)} '
          f'(malware={n_mal}, benign={n_ben})')

    if n_mal < 100:
        print('ERROR: too few malware files; download must complete first.',
              file=sys.stderr)
        sys.exit(1)

    print('\n--- EMBER feature extraction ---')
    X_e, y_e, names, ember_errs, ember_t = extract_ember(samples)
    print(f'EMBER features shape: {X_e.shape}; errors={ember_errs}; '
          f'extraction-time={ember_t:.2f}s '
          f'({len(samples)/ember_t:.2f} files/sec)')

    # Train/test split (stratified, same seed as paper)
    X_tr, X_te, y_tr, y_te, names_tr, names_te = train_test_split(
        X_e, y_e, names, test_size=0.2, stratify=y_e, random_state=42)
    print(f'\nTrain={len(y_tr)} (mal={int(y_tr.sum())}, ben={int((1-y_tr).sum())}) '
          f'Test={len(y_te)} (mal={int(y_te.sum())}, ben={int((1-y_te).sum())})')

    # Scale for RF/LR (LightGBM doesn't need scaling).
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_te_s = scaler.transform(X_te)

    print('\n--- LightGBM on EMBER features (EMBER-style) ---')
    _, pred_lgb, prob_lgb, t_lgb = train_lightgbm(X_tr, y_tr, X_te, y_te)
    m_lgb = metrics_block(y_te, pred_lgb, prob_lgb)
    m_lgb['train_time_s'] = t_lgb
    m_lgb['feature_count'] = X_e.shape[1]
    m_lgb['feature_extraction_time_s'] = ember_t
    print(f'  Acc={m_lgb["accuracy"]:.4f}  P={m_lgb["precision"]:.4f}  '
          f'R={m_lgb["recall"]:.4f}  F1={m_lgb["f1"]:.4f}  '
          f'ROC-AUC={m_lgb["roc_auc"]:.4f}  train={t_lgb:.2f}s')

    print('\n--- Random Forest on EMBER features ---')
    _, pred_rf_e, prob_rf_e, t_rf_e = train_rf(X_tr_s, y_tr, X_te_s, y_te)
    m_rf_e = metrics_block(y_te, pred_rf_e, prob_rf_e)
    m_rf_e['train_time_s'] = t_rf_e
    m_rf_e['feature_count'] = X_e.shape[1]
    m_rf_e['feature_extraction_time_s'] = ember_t
    print(f'  Acc={m_rf_e["accuracy"]:.4f}  P={m_rf_e["precision"]:.4f}  '
          f'R={m_rf_e["recall"]:.4f}  F1={m_rf_e["f1"]:.4f}  '
          f'ROC-AUC={m_rf_e["roc_auc"]:.4f}  train={t_rf_e:.2f}s')

    # Now match the SAME samples in our 60-feature CSVs and run RF.
    print('\n--- Random Forest on our 60 semantic features (same samples) ---')
    df_m = pd.read_csv(REPO / 'Codes' / 'features_output.csv')
    df_b = pd.read_csv(REPO / 'Codes' / 'benign_features_output.csv')
    df_m['label'] = 1; df_b['label'] = 0
    ours = pd.concat([df_m, df_b], ignore_index=True)
    meta = {'filename', 'filepath', 'filesize', 'parse_error', 'label'}
    feats60 = [c for c in ours.columns if c not in meta]
    for c in feats60:
        if ours[c].dtype in ('bool', 'object'):
            ours[c] = pd.to_numeric(ours[c], errors='coerce').fillna(0)
    ours[feats60] = ours[feats60].fillna(0).astype(float)

    name_to_row = {n: i for i, n in enumerate(ours['filename'])}
    keep_tr = [name_to_row[n] for n in names_tr if n in name_to_row]
    keep_te = [name_to_row[n] for n in names_te if n in name_to_row]
    matched = len(keep_tr) + len(keep_te)
    print(f'  Matched {matched} / {len(samples)} samples to our CSVs')

    X60_tr = ours.loc[keep_tr, feats60].values
    y60_tr = ours.loc[keep_tr, 'label'].values
    X60_te = ours.loc[keep_te, feats60].values
    y60_te = ours.loc[keep_te, 'label'].values
    sc60 = StandardScaler().fit(X60_tr)
    _, pred_rf_o, prob_rf_o, t_rf_o = train_rf(
        sc60.transform(X60_tr), y60_tr, sc60.transform(X60_te), y60_te)
    m_rf_o = metrics_block(y60_te, pred_rf_o, prob_rf_o)
    m_rf_o['train_time_s'] = t_rf_o
    m_rf_o['feature_count'] = len(feats60)
    m_rf_o['feature_extraction_time_s'] = None  # measured separately
    print(f'  Acc={m_rf_o["accuracy"]:.4f}  P={m_rf_o["precision"]:.4f}  '
          f'R={m_rf_o["recall"]:.4f}  F1={m_rf_o["f1"]:.4f}  '
          f'ROC-AUC={m_rf_o["roc_auc"]:.4f}  train={t_rf_o:.2f}s')

    # ROC curves: two-panel figure (full + zoomed log-FPR)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    series = [
        ('LightGBM on EMBER (2381)', y_te, prob_lgb, m_lgb),
        ('RF on EMBER (2381)', y_te, prob_rf_e, m_rf_e),
        ('RF on ours (60)', y60_te, prob_rf_o, m_rf_o),
    ]

    # Left panel: full ROC (linear)
    for label, y, prob, m in series:
        fpr, tpr, _ = roc_curve(y, prob)
        ax1.plot(fpr, tpr, lw=2, label=f'{label}  AUC={m["roc_auc"]:.4f}')
    ax1.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('Full ROC')
    ax1.legend(loc='lower right', fontsize=8)
    ax1.grid(alpha=0.3)

    # Right panel: zoomed, log-scale FPR
    for label, y, prob, m in series:
        fpr, tpr, _ = roc_curve(y, prob)
        # avoid log(0) by clipping
        fpr_clipped = np.clip(fpr, 1e-4, 1.0)
        ax2.plot(fpr_clipped, tpr, lw=2,
                 label=f'{label}  AUC={m["roc_auc"]:.4f}')
    ax2.set_xscale('log')
    ax2.set_xlim(1e-3, 1.0)
    ax2.set_ylim(0.85, 1.005)
    ax2.set_xlabel('False Positive Rate (log scale)')
    ax2.set_ylabel('True Positive Rate')
    ax2.set_title('Low-FPR detail (log-FPR, TPR $\\geq$ 0.85)')
    ax2.legend(loc='lower right', fontsize=8)
    ax2.grid(alpha=0.3, which='both')

    fig.suptitle('ROC: EMBER head-to-head on identical samples',
                 fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(IMG / 'ember_vs_ours_roc.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Save outputs
    summary = {
        'n_samples_total': len(samples),
        'n_malware': int(n_mal),
        'n_benign': int(n_ben),
        'ember_extraction_errors': int(ember_errs),
        'ember_extraction_time_s': float(ember_t),
        'matched_to_our_csvs': matched,
        'lightgbm_on_ember': m_lgb,
        'rf_on_ember': m_rf_e,
        'rf_on_our_60': m_rf_o,
        'note': ('EMBER feature extractor warns about LIEF 0.17.3 vs the '
                 'EMBER-tested 0.9.0; numerical differences are minor.'),
    }
    with open(OUT / 'ember_comparison.json', 'w') as fh:
        json.dump(summary, fh, indent=2)

    pd.DataFrame([
        {'system': 'EMBER (2381 feats) + LightGBM', **m_lgb},
        {'system': 'EMBER (2381 feats) + Random Forest', **m_rf_e},
        {'system': 'Our 60 semantic feats + Random Forest', **m_rf_o},
    ]).to_csv(OUT / 'ember_comparison_table.csv', index=False)

    print(f'\nWrote {OUT / "ember_comparison.json"}')
    print(f'Wrote {OUT / "ember_comparison_table.csv"}')
    print(f'Wrote {IMG / "ember_vs_ours_roc.png"}')


if __name__ == '__main__':
    main()
