#!/usr/bin/env python3
"""
Subsystem-feature robustness analysis (response to Reviewer 1).

R1 flagged the claim "malware predominantly uses the GUI subsystem while
many legitimate tools use the console subsystem" as a strong statement that
needs evidence. This script provides the evidence by:

  (1) Reporting the actual joint distribution of subsystem x class.
  (2) Training a SUBSYSTEM-ONLY classifier to upper-bound how much accuracy
      a single feature can deliver.
  (3) Training a DROP-SUBSYSTEM classifier to show the model's redundancy
      when subsystem is removed.
  (4) Holding out SysInternals benign samples and re-running, so we can see
      whether the subsystem signal survives a less-biased benign source.
  (5) Reporting per-subsystem stratified precision/recall (do we still
      separate malware-vs-benign within the GUI cohort and within the
      Console cohort?).

Outputs:
  - Output/subsystem_robustness.json
  - Output/subsystem_robustness_table.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

# Filenames known to be third-party benign (NOT from Microsoft SysInternals).
# Identified by inspection of benign_features_output.csv. Uses exact match.
NON_SYSINTERNALS = {
    # 7-Zip
    '7z2301-x64.exe',
    # Notepad++ ecosystem
    'benign_notepad++.exe', 'benign_GUP.exe',
    'benign_NppConverter.dll', 'benign_NppExport.dll',
    'benign_mimeTools.dll', 'benign_nppPluginList.dll',
    # CMake
    'benign_cmake-gui.exe', 'benign_cmake.exe',
    'benign_cmcldeps.exe', 'benign_cpack.exe', 'benign_ctest.exe',
    # Python ecosystem
    'benign_python.exe', 'benign_pythonw.exe',
    'benign_python3.dll', 'benign_python312.dll',
    'benign_libcrypto-3.dll', 'benign_libffi-8.dll', 'benign_libssl-3.dll',
    'benign_sqlite3.dll', 'benign_vcruntime140.dll', 'benign_vcruntime140_1.dll',
}


def load(malware_csv: Path, benign_csv: Path):
    df_m = pd.read_csv(malware_csv); df_m['label'] = 1; df_m['source'] = 'malwarebazaar'
    df_b = pd.read_csv(benign_csv);  df_b['label'] = 0
    df_b['source'] = df_b['filename'].apply(
        lambda n: 'third_party' if n in NON_SYSINTERNALS else 'sysinternals'
    )
    df = pd.concat([df_m, df_b], ignore_index=True)
    meta = {'filename', 'filepath', 'filesize', 'parse_error',
            'label', 'label_name', 'source'}
    feats = [c for c in df.columns if c not in meta]
    for c in feats:
        if df[c].dtype in ('bool', 'object'):
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
    df[feats] = df[feats].fillna(0).astype(float)
    return df, feats


def cv_eval(X, y, feature_names, seed=42):
    """5-fold stratified CV; returns mean accuracy, F1, plus mean RF importances."""
    from sklearn.metrics import accuracy_score, f1_score
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    accs, f1s = [], []
    importances = np.zeros(X.shape[1])
    for tr, te in skf.split(X, y):
        scaler = StandardScaler().fit(X[tr])
        Xtr = scaler.transform(X[tr]); Xte = scaler.transform(X[te])
        clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
        clf.fit(Xtr, y[tr])
        pred = clf.predict(Xte)
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred))
        importances += clf.feature_importances_
    importances /= 5.0
    return {
        'accuracy_mean': float(np.mean(accs)),
        'accuracy_std': float(np.std(accs)),
        'f1_mean': float(np.mean(f1s)),
        'f1_std': float(np.std(f1s)),
        'importances': dict(zip(feature_names, importances.tolist())),
    }


def joint_distribution(df):
    """Subsystem x class crosstab and per-subsystem class probabilities."""
    sub_map = {1: 'Native', 2: 'GUI', 3: 'Console',
               9: 'EFI app', 10: 'EFI boot', 11: 'EFI runtime', 12: 'EFI ROM'}
    df = df.copy()
    df['subsystem_name'] = df['subsystem'].map(sub_map).fillna(
        df['subsystem'].astype(str))
    ct = pd.crosstab(df['subsystem_name'], df['label'],
                     margins=True, margins_name='Total').rename(
        columns={0: 'benign', 1: 'malware'})
    p_malware = (ct['malware'] / ct['Total']).round(4)
    return ct, p_malware


def main():
    here = Path(__file__).resolve().parent
    repo = here.parent

    df, feats = load(here / 'features_output.csv',
                     here / 'benign_features_output.csv')
    print(f'Total: {len(df)} ({(df.label==1).sum()} malware, '
          f'{(df.label==0).sum()} benign; {(df.source=="sysinternals").sum()} '
          f'SysInternals + {(df.source=="third_party").sum()} third-party)')

    results = {}

    # (1) Joint distribution
    print('\n=== (1) Subsystem x Class joint distribution ===')
    ct, pm = joint_distribution(df)
    print(ct)
    print('\nP(malware | subsystem):')
    print(pm)
    results['joint_distribution'] = {
        'crosstab': ct.to_dict(),
        'p_malware_given_subsystem': pm.to_dict(),
    }

    print('\nBenign subsystem split by source:')
    bcross = pd.crosstab(df.loc[df.label == 0, 'source'],
                         df.loc[df.label == 0, 'subsystem'])
    print(bcross)
    results['benign_subsystem_by_source'] = bcross.to_dict()

    # (2) Subsystem-only classifier
    print('\n=== (2) Subsystem-ONLY classifier (1 feature) ===')
    X1 = df[['subsystem']].values
    y = df['label'].values
    r1 = cv_eval(X1, y, ['subsystem'])
    print(f'  Accuracy: {r1["accuracy_mean"]:.4f} +/- {r1["accuracy_std"]:.4f}')
    print(f'  F1:       {r1["f1_mean"]:.4f} +/- {r1["f1_std"]:.4f}')
    results['subsystem_only'] = {k: v for k, v in r1.items() if k != 'importances'}

    # (3) Drop-subsystem classifier
    print('\n=== (3) Drop-SUBSYSTEM classifier (59 features) ===')
    feats_no_sub = [f for f in feats if f != 'subsystem']
    X_drop = df[feats_no_sub].values
    r2 = cv_eval(X_drop, y, feats_no_sub)
    print(f'  Accuracy: {r2["accuracy_mean"]:.4f} +/- {r2["accuracy_std"]:.4f}')
    print(f'  F1:       {r2["f1_mean"]:.4f} +/- {r2["f1_std"]:.4f}')
    top10 = sorted(r2['importances'].items(), key=lambda x: -x[1])[:10]
    print('  Top 10 features when subsystem is removed:')
    for name, imp in top10:
        print(f'    {name:30s} {imp:.4f}')
    results['drop_subsystem'] = {
        'accuracy_mean': r2['accuracy_mean'],
        'accuracy_std': r2['accuracy_std'],
        'f1_mean': r2['f1_mean'],
        'f1_std': r2['f1_std'],
        'top10_features': top10,
    }

    # (4) All-features baseline for comparison
    print('\n=== (4) All-features baseline (60 features) ===')
    X_all = df[feats].values
    r3 = cv_eval(X_all, y, feats)
    print(f'  Accuracy: {r3["accuracy_mean"]:.4f} +/- {r3["accuracy_std"]:.4f}')
    print(f'  F1:       {r3["f1_mean"]:.4f} +/- {r3["f1_std"]:.4f}')
    print(f'  Subsystem importance: {r3["importances"]["subsystem"]:.4f}')
    results['all_features'] = {
        'accuracy_mean': r3['accuracy_mean'],
        'accuracy_std': r3['accuracy_std'],
        'f1_mean': r3['f1_mean'],
        'f1_std': r3['f1_std'],
        'subsystem_importance': r3['importances']['subsystem'],
    }

    # (5) Hold out SysInternals benign — re-fit with third-party benign only
    print('\n=== (5) Hold-out SysInternals: train+test on third-party benign + malware ===')
    df_holdout = df[(df['source'] == 'third_party') | (df['label'] == 1)].copy()
    print(f'  Samples: {len(df_holdout)} '
          f'({(df_holdout.label==1).sum()} malware, '
          f'{(df_holdout.label==0).sum()} third-party benign)')
    if (df_holdout.label == 0).sum() >= 10:
        Xh = df_holdout[feats].values
        yh = df_holdout['label'].values
        rh = cv_eval(Xh, yh, feats)
        print(f'  Accuracy: {rh["accuracy_mean"]:.4f} +/- {rh["accuracy_std"]:.4f}')
        print(f'  F1:       {rh["f1_mean"]:.4f} +/- {rh["f1_std"]:.4f}')
        print(f'  Subsystem importance: {rh["importances"]["subsystem"]:.4f} '
              f'(was {r3["importances"]["subsystem"]:.4f} on full data)')
        top5 = sorted(rh['importances'].items(), key=lambda x: -x[1])[:5]
        print('  Top 5 features in held-out experiment:')
        for name, imp in top5:
            print(f'    {name:30s} {imp:.4f}')
        # subsystem distribution within third-party benign
        tps = df.loc[(df.source == 'third_party') & (df.label == 0), 'subsystem']
        print(f'  Third-party benign subsystem distribution: '
              f'{tps.value_counts().to_dict()}')
        results['holdout_sysinternals'] = {
            'n_third_party_benign': int((df_holdout.label == 0).sum()),
            'accuracy_mean': rh['accuracy_mean'],
            'accuracy_std': rh['accuracy_std'],
            'f1_mean': rh['f1_mean'],
            'f1_std': rh['f1_std'],
            'subsystem_importance': rh['importances']['subsystem'],
            'top5_features': top5,
            'third_party_benign_subsystem': tps.value_counts().to_dict(),
        }
    else:
        print('  Not enough third-party benign samples for CV; skipping.')

    # (6) Stratified per-subsystem precision/recall
    print('\n=== (6) Per-subsystem stratified eval (full features, full data) ===')
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    Xa = df[feats].values
    ya = df['label'].values
    sub = df['subsystem'].values
    oof_pred = np.full(len(df), -1, dtype=int)
    for tr, te in skf.split(Xa, ya):
        scaler = StandardScaler().fit(Xa[tr])
        clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)
        clf.fit(scaler.transform(Xa[tr]), ya[tr])
        oof_pred[te] = clf.predict(scaler.transform(Xa[te]))

    per_sub = {}
    for s in sorted(np.unique(sub)):
        mask = (sub == s)
        if mask.sum() < 5:
            continue
        n_m = int(((ya == 1) & mask).sum())
        n_b = int(((ya == 0) & mask).sum())
        if n_m == 0 or n_b == 0:
            print(f'  subsystem={int(s):>2}: '
                  f'malware={n_m}, benign={n_b} '
                  f'-> only one class; skipping per-class scores')
            per_sub[int(s)] = {'n_malware': n_m, 'n_benign': n_b}
            continue
        from sklearn.metrics import precision_score, recall_score
        prec = precision_score(ya[mask], oof_pred[mask], zero_division=0)
        rec = recall_score(ya[mask], oof_pred[mask], zero_division=0)
        acc = (oof_pred[mask] == ya[mask]).mean()
        per_sub[int(s)] = {
            'n_malware': n_m, 'n_benign': n_b,
            'accuracy': float(acc),
            'malware_precision': float(prec),
            'malware_recall': float(rec),
        }
        print(f'  subsystem={int(s):>2}: '
              f'malware={n_m:>4}, benign={n_b:>3}, '
              f'acc={acc:.4f}, malware-precision={prec:.4f}, recall={rec:.4f}')
    results['per_subsystem'] = per_sub

    # save
    out_dir = repo / 'Output'
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / 'subsystem_robustness.json', 'w') as fh:
        json.dump(results, fh, indent=2, default=str)

    # flat table summary
    summary = pd.DataFrame([
        {'experiment': 'all_features',
         'accuracy': r3['accuracy_mean'], 'f1': r3['f1_mean'],
         'subsystem_importance': r3['importances']['subsystem']},
        {'experiment': 'subsystem_only',
         'accuracy': r1['accuracy_mean'], 'f1': r1['f1_mean'],
         'subsystem_importance': 1.0},
        {'experiment': 'drop_subsystem',
         'accuracy': r2['accuracy_mean'], 'f1': r2['f1_mean'],
         'subsystem_importance': 0.0},
    ])
    if 'holdout_sysinternals' in results:
        summary = pd.concat([summary, pd.DataFrame([{
            'experiment': 'holdout_sysinternals',
            'accuracy': results['holdout_sysinternals']['accuracy_mean'],
            'f1': results['holdout_sysinternals']['f1_mean'],
            'subsystem_importance':
                results['holdout_sysinternals']['subsystem_importance']
        }])], ignore_index=True)

    summary.to_csv(out_dir / 'subsystem_robustness_table.csv', index=False)
    print(f'\nWrote {out_dir / "subsystem_robustness.json"}')
    print(f'Wrote {out_dir / "subsystem_robustness_table.csv"}')


if __name__ == '__main__':
    main()
