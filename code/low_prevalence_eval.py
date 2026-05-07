#!/usr/bin/env python3
"""
Low-prevalence evaluation for malware-vs-benign classification.

Addresses Reviewer 2's central concern: in deployment, malware is rare,
not 88% of the test set. We evaluate detector performance under realistic
deployment priors using out-of-fold predictions from 5-fold stratified CV.

Method:
  1. 5-fold stratified CV -> out-of-fold P(malware|x) for every sample.
  2. Sweep decision thresholds; at each threshold compute TPR (on malware)
     and FPR (on benign) from out-of-fold predictions.
  3. For each deployment prior pi in {0.001, 0.01, 0.05, 0.1, 0.5, 0.88},
     compute precision/PPV via Bayes' rule:
         PPV = pi*TPR / (pi*TPR + (1-pi)*FPR)
     and pick the threshold that maximises F1 at that prior.
  4. Report ROC-AUC, PR-AUC, plus a table of metrics per prior.

Outputs:
  - Output/low_prevalence_metrics.json
  - Output/low_prevalence_table.csv
  - Image/low_prevalence_roc.png
  - Image/low_prevalence_pr.png
  - Image/low_prevalence_ppv_curve.png
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

DEPLOYMENT_PRIORS = [0.001, 0.005, 0.01, 0.05, 0.10, 0.50, 0.882]


def wilson_interval(k, n, z=1.96):
    """Two-sided Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def load_data(malware_csv: Path, benign_csv: Path):
    df_m = pd.read_csv(malware_csv); df_m['label'] = 1
    df_b = pd.read_csv(benign_csv);  df_b['label'] = 0
    df = pd.concat([df_m, df_b], ignore_index=True)

    meta = {'filename', 'filepath', 'filesize', 'parse_error', 'label', 'label_name'}
    feats = [c for c in df.columns if c not in meta]

    for c in feats:
        if df[c].dtype == 'bool' or df[c].dtype == 'object':
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
    df[feats] = df[feats].fillna(0).astype(float)

    return df, feats


def oof_probabilities(X, y, clf_factory, n_splits=5, seed=42):
    """Return out-of-fold P(malware|x) for every sample."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    for tr_idx, te_idx in skf.split(X, y):
        scaler = StandardScaler().fit(X[tr_idx])
        Xtr = scaler.transform(X[tr_idx])
        Xte = scaler.transform(X[te_idx])
        clf = clf_factory()
        clf.fit(Xtr, y[tr_idx])
        oof[te_idx] = clf.predict_proba(Xte)[:, 1]
    return oof


def sweep_thresholds(y_true, y_score, n_points=2001):
    """Return TPR, FPR, threshold arrays sorted by threshold."""
    thresholds = np.linspace(0.0, 1.0, n_points)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = pos.sum()
    n_neg = neg.sum()
    tpr = np.array([(y_score[pos] >= t).sum() / n_pos for t in thresholds])
    fpr = np.array([(y_score[neg] >= t).sum() / n_neg for t in thresholds])
    return thresholds, tpr, fpr


def metrics_at_prior(tpr, fpr, thresholds, prior, n_benign, n_malware):
    """Compute deployment-prior-adjusted metrics across thresholds and pick best F1.

    Also reports a Wilson 95% upper bound on FPR (and the resulting worst-case
    PPV) so the small benign sample size is not hidden.
    """
    denom = prior * tpr + (1.0 - prior) * fpr
    with np.errstate(divide='ignore', invalid='ignore'):
        ppv = np.where(denom > 0, (prior * tpr) / denom, 0.0)
    recall = tpr
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = np.where((ppv + recall) > 0, 2 * ppv * recall / (ppv + recall), 0.0)

    best = int(np.argmax(f1))
    accuracy = prior * tpr[best] + (1.0 - prior) * (1.0 - fpr[best])

    # Wilson 95% CI for FPR using observed false positives / benign count.
    fp_count = int(round(fpr[best] * n_benign))
    fpr_lo, fpr_hi = wilson_interval(fp_count, n_benign)

    # Worst-case PPV uses the upper bound of FPR.
    worst_denom = prior * tpr[best] + (1.0 - prior) * fpr_hi
    worst_ppv = (prior * tpr[best]) / worst_denom if worst_denom > 0 else 0.0

    return {
        'prior': prior,
        'best_threshold': float(thresholds[best]),
        'tpr_recall': float(tpr[best]),
        'fpr': float(fpr[best]),
        'fpr_wilson_95_upper': float(fpr_hi),
        'precision_ppv': float(ppv[best]),
        'precision_ppv_worst_case': float(worst_ppv),
        'f1': float(f1[best]),
        'accuracy': float(accuracy),
    }


def plot_roc(y, scores, model_name, out_path):
    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve (out-of-fold) — {model_name}')
    plt.legend(loc='lower right')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    return auc


def plot_pr_at_prior(y, scores, model_name, out_path):
    """PR curve adjusted to multiple deployment priors using PPV reweighting."""
    thresholds, tpr, fpr = sweep_thresholds(y, scores, n_points=2001)

    plt.figure(figsize=(7, 5.5))
    for prior in [0.001, 0.01, 0.05, 0.10, 0.50, 0.882]:
        denom = prior * tpr + (1.0 - prior) * fpr
        with np.errstate(divide='ignore', invalid='ignore'):
            ppv = np.where(denom > 0, (prior * tpr) / denom, 0.0)
        order = np.argsort(tpr)
        plt.plot(tpr[order], ppv[order], lw=1.8,
                 label=f'prior={prior:.3f}')
    plt.xlabel('Recall (TPR on malware)')
    plt.ylabel('Precision (PPV at deployment prior)')
    plt.title(f'Precision–Recall under deployment priors — {model_name}')
    plt.legend(loc='lower left', fontsize=9)
    plt.grid(alpha=0.3)
    plt.ylim(-0.02, 1.02)
    plt.xlim(-0.02, 1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_ppv_vs_prevalence(y, scores, model_name, out_path,
                           target_recalls=(0.95, 0.99, 0.999)):
    """At fixed recall levels, show how PPV degrades as prevalence drops."""
    thresholds, tpr, fpr = sweep_thresholds(y, scores, n_points=4001)
    priors = np.logspace(-4, 0, 200)

    plt.figure(figsize=(7, 5.5))
    for r in target_recalls:
        # smallest threshold giving recall >= r
        ok = np.where(tpr >= r)[0]
        if len(ok) == 0:
            continue
        idx = ok[np.argmax(thresholds[ok])]  # highest threshold among those
        achieved_tpr = tpr[idx]
        achieved_fpr = fpr[idx]
        ppv = (priors * achieved_tpr) / (priors * achieved_tpr + (1 - priors) * achieved_fpr)
        plt.semilogx(priors, ppv, lw=2,
                     label=f'recall>={r:.3f} (FPR={achieved_fpr:.4f})')
    plt.xlabel('Deployment malware prevalence (log scale)')
    plt.ylabel('PPV (precision)')
    plt.title(f'PPV vs deployment prevalence — {model_name}')
    plt.legend(loc='lower right', fontsize=9)
    plt.grid(alpha=0.3, which='both')
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    here = Path(__file__).resolve().parent
    repo = here.parent

    df, feats = load_data(here / 'features_output.csv',
                          here / 'benign_features_output.csv')
    X = df[feats].values
    y = df['label'].values
    print(f'Loaded {len(df)} samples ({y.sum()} malware, {(1-y).sum()} benign), '
          f'{len(feats)} features')

    classifiers = {
        'Random Forest': lambda: RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=42),
        'Gradient Boosting': lambda: GradientBoostingClassifier(
            n_estimators=200, random_state=42),
        'Logistic Regression': lambda: LogisticRegression(
            max_iter=2000, random_state=42),
    }

    img_dir = repo / 'Image'
    out_dir = repo / 'Output'
    img_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)

    all_results = {}
    rows = []

    for name, factory in classifiers.items():
        print(f'\n=== {name} ===')
        oof = oof_probabilities(X, y, factory, n_splits=5, seed=42)

        roc_auc = roc_auc_score(y, oof)
        pr_auc = average_precision_score(y, oof)
        print(f'  ROC-AUC (out-of-fold): {roc_auc:.4f}')
        print(f'  PR-AUC  (out-of-fold): {pr_auc:.4f}')

        thresholds, tpr, fpr = sweep_thresholds(y, oof, n_points=2001)

        n_benign = int((y == 0).sum())
        n_malware = int((y == 1).sum())

        per_prior = []
        for prior in DEPLOYMENT_PRIORS:
            m = metrics_at_prior(tpr, fpr, thresholds, prior, n_benign, n_malware)
            per_prior.append(m)
            rows.append({'classifier': name, **m})
            print(f'  prior={prior:>5.3f}  thr={m["best_threshold"]:.3f}  '
                  f'recall={m["tpr_recall"]:.4f}  FPR={m["fpr"]:.4f}  '
                  f'(95% upper {m["fpr_wilson_95_upper"]:.4f})  '
                  f'PPV={m["precision_ppv"]:.4f}  '
                  f'(worst-case {m["precision_ppv_worst_case"]:.4f})  '
                  f'F1={m["f1"]:.4f}')

        all_results[name] = {
            'roc_auc': float(roc_auc),
            'pr_auc': float(pr_auc),
            'per_prior': per_prior,
        }

        slug = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        plot_roc(y, oof, name, img_dir / f'roc_{slug}.png')
        plot_pr_at_prior(y, oof, name, img_dir / f'pr_priors_{slug}.png')
        plot_ppv_vs_prevalence(y, oof, name, img_dir / f'ppv_vs_prevalence_{slug}.png')

    # combined PPV-vs-prevalence figure for the paper
    plt.figure(figsize=(7.5, 5.5))
    priors = np.logspace(-4, 0, 200)
    for name, factory in classifiers.items():
        oof = oof_probabilities(X, y, factory, n_splits=5, seed=42)
        thresholds, tpr, fpr = sweep_thresholds(y, oof, n_points=4001)
        # threshold that hits recall>=0.95 at highest threshold
        ok = np.where(tpr >= 0.95)[0]
        if len(ok) == 0:
            continue
        idx = ok[np.argmax(thresholds[ok])]
        achieved_tpr = tpr[idx]
        achieved_fpr = fpr[idx]
        ppv = (priors * achieved_tpr) / (priors * achieved_tpr + (1 - priors) * achieved_fpr)
        plt.semilogx(priors, ppv, lw=2,
                     label=f'{name} (FPR={achieved_fpr:.4f}, TPR={achieved_tpr:.3f})')
    plt.axvline(0.01, color='gray', linestyle=':', alpha=0.6)
    plt.text(0.01, 0.05, ' 1% prevalence', fontsize=8, color='gray')
    plt.xlabel('Deployment malware prevalence (log scale)')
    plt.ylabel('PPV (precision) at recall ≥ 0.95')
    plt.title('PPV degradation under realistic deployment prevalence')
    plt.legend(loc='lower right', fontsize=9)
    plt.grid(alpha=0.3, which='both')
    plt.ylim(-0.02, 1.02)
    plt.tight_layout()
    plt.savefig(img_dir / 'low_prevalence_ppv_combined.png',
                dpi=150, bbox_inches='tight')
    plt.close()

    with open(out_dir / 'low_prevalence_metrics.json', 'w') as fh:
        json.dump(all_results, fh, indent=2)
    pd.DataFrame(rows).to_csv(out_dir / 'low_prevalence_table.csv', index=False)

    print(f'\nWrote {out_dir / "low_prevalence_metrics.json"}')
    print(f'Wrote {out_dir / "low_prevalence_table.csv"}')
    print(f'Wrote figures to {img_dir}/')


if __name__ == '__main__':
    main()
