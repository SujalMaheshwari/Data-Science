import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
    roc_curve, classification_report,
)
import warnings
warnings.filterwarnings('ignore')


df = pd.read_csv('heart_disease.csv')
print(f"Dataset shape : {df.shape}")
print(f"Target balance: {dict(df['target'].value_counts())}\n")

X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Train size: {X_train.shape[0]}   Test size: {X_test.shape[0]}\n")

models = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('clf',   LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    'KNN': Pipeline([
        ('scaler', StandardScaler()),
        ('clf',   KNeighborsClassifier(n_neighbors=7)),
    ]),
    'Decision Tree': Pipeline([
        ('scaler', StandardScaler()),
        ('clf',   DecisionTreeClassifier(max_depth=5, random_state=42)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy')

    results[name] = {
        'Accuracy' : accuracy_score(y_test, y_pred),
        'F1'       : f1_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall'   : recall_score(y_test, y_pred),
        'AUC'      : roc_auc_score(y_test, y_prob),
        'CV_mean'  : cv_scores.mean(),
        'CV_std'   : cv_scores.std(),
        'y_pred'   : y_pred,
        'y_prob'   : y_prob,
        'cm'       : confusion_matrix(y_test, y_pred),
    }
    print(f"\n── {name} ──")
    print(classification_report(y_test, y_pred,
                                target_names=['No Disease', 'Disease']))

print("\n" + "="*80)
print(f"{'ALGORITHM':<22} {'ACCURACY':>9} {'F1 SCORE':>9} {'PRECISION':>10} "
      f"{'RECALL':>8} {'ROC-AUC':>9} {'CV ACC':>15}")
print("-"*80)
for name, r in results.items():
    print(f"{name:<22} {r['Accuracy']:>9.4f} {r['F1']:>9.4f} {r['Precision']:>10.4f} "
        f"{r['Recall']:>8.4f} {r['AUC']:>9.4f} "
        f"{r['CV_mean']:>8.4f}±{r['CV_std']:.4f}")
print("="*80)

best = max(results, key=lambda n: results[n]['AUC'])
print(f"\nBest Overall Algorithm (by AUC): {best}")

COLORS = {
    'Logistic Regression': '#4FC3F7',
    'KNN':                 '#FFB74D',
    'Decision Tree':       '#81C784',
}
BG, CARD, TXT = '#0d1117', '#161b27', '#e6edf3'

plt.rcParams.update({
    'figure.facecolor': BG,  'axes.facecolor': CARD,
    'axes.edgecolor':  '#30363d', 'axes.labelcolor': TXT,
    'xtick.color': TXT, 'ytick.color': TXT,
    'text.color':  TXT, 'grid.color':  '#21262d',
    'font.family': 'DejaVu Sans',
})

names  = list(results.keys())
colors = [COLORS[n] for n in names]

fig = plt.figure(figsize=(20, 18), facecolor=BG)
fig.suptitle(
    'Heart Disease Classification  ·  ML Algorithm Performance Comparison',
    fontsize=20, fontweight='bold', color=TXT, y=0.99)
gs = GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38)

ax1 = fig.add_subplot(gs[0, :2])
metric_keys = ['Accuracy', 'F1', 'Precision', 'Recall', 'AUC']
x = np.arange(len(metric_keys)); w = 0.25
for i, (nm, c) in enumerate(zip(names, colors)):
    vals = [results[nm][m] for m in metric_keys]
    bars = ax1.bar(x + i*w, vals, w, label=nm, color=c, alpha=0.9, zorder=3)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + .005,
                f'{v:.2f}', ha='center', va='bottom', fontsize=7.5, color=TXT)
ax1.set_xticks(x + w)
ax1.set_xticklabels(metric_keys, fontsize=11)
ax1.set_ylim(.4, 1.08)
ax1.set_title('Performance Metrics Comparison', fontsize=13, color=TXT, pad=8)
ax1.legend(fontsize=9, framealpha=0.3)
ax1.grid(axis='y', alpha=0.35, zorder=0)

ax2 = fig.add_subplot(gs[0, 2])
cvmeans = [results[n]['CV_mean'] for n in names]
cvstds  = [results[n]['CV_std']  for n in names]
bars = ax2.bar(names, cvmeans, color=colors, alpha=0.9,
            yerr=cvstds, capsize=7,
            error_kw={'color': TXT, 'lw': 2}, zorder=3)
for b, v in zip(bars, cvmeans):
    ax2.text(b.get_x() + b.get_width()/2, b.get_height() + .02,
            f'{v:.3f}', ha='center', va='bottom', fontsize=10, color=TXT, fontweight='bold')
ax2.set_ylim(.4, 1.05)
ax2.set_title('5-Fold CV Accuracy ± Std', fontsize=13, color=TXT, pad=8)
ax2.set_xticklabels(names, rotation=14, ha='right', fontsize=9)
ax2.grid(axis='y', alpha=0.35)

from matplotlib.colors import LinearSegmentedColormap
for i, (nm, c) in enumerate(zip(names, colors)):
    ax = fig.add_subplot(gs[1, i])
    cmap = LinearSegmentedColormap.from_list('custom', [CARD, c])
    sns.heatmap(results[nm]['cm'], annot=True, fmt='d', cmap=cmap, ax=ax,
                cbar=False, linewidths=1.5, linecolor=BG,
                annot_kws={'size': 18, 'weight': 'bold'})
    ax.set_title(nm, fontsize=11, color=TXT, pad=6)
    ax.set_xlabel('Predicted', fontsize=9)
    ax.set_ylabel('Actual',    fontsize=9)
    ax.set_xticklabels(['No Disease', 'Disease'], fontsize=8)
    ax.set_yticklabels(['No Disease', 'Disease'], fontsize=8, rotation=0)

ax5 = fig.add_subplot(gs[2, :2])
for nm, c in zip(names, colors):
    fpr, tpr, _ = roc_curve(y_test, results[nm]['y_prob'])
    ax5.plot(fpr, tpr, color=c, lw=2.8,
            label=f'{nm}  (AUC = {results[nm]["AUC"]:.3f})')
    ax5.fill_between(fpr, tpr, alpha=0.06, color=c)
ax5.plot([0, 1], [0, 1], '--', color='#888', lw=1.2, label='Random Baseline')
ax5.set_xlabel('False Positive Rate', fontsize=11)
ax5.set_ylabel('True Positive Rate',  fontsize=11)
ax5.set_title('ROC Curves', fontsize=13, color=TXT, pad=8)
ax5.legend(loc='lower right', fontsize=10, framealpha=0.3)
ax5.grid(alpha=0.3)

ax6 = fig.add_subplot(gs[2, 2])
ax6.axis('off')
headers = ['Algorithm', 'Acc', 'F1', 'Prec', 'Rec', 'AUC']
tdata = [[nm,
        f"{results[nm]['Accuracy']:.3f}",
        f"{results[nm]['F1']:.3f}",
        f"{results[nm]['Precision']:.3f}",
        f"{results[nm]['Recall']:.3f}",
        f"{results[nm]['AUC']:.3f}"]
        for nm in names]

best_per_col = {}
for ci, mkey in enumerate(['Accuracy', 'F1', 'Precision', 'Recall', 'AUC']):
    best_per_col[ci + 1] = max(names, key=lambda n: results[n][mkey])

tbl = ax6.table(cellText=tdata, colLabels=headers, loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1.1, 2.3)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor('#30363d')
        cell.set_text_props(color=TXT, weight='bold')
    else:
        is_best = c in best_per_col and best_per_col[c] == names[r - 1]
        cell.set_facecolor('#1f3a1f' if is_best else CARD)
        cell.set_text_props(color='#81C784' if is_best else TXT,
                            weight='bold' if is_best else 'normal')
    cell.set_edgecolor('#30363d')
ax6.set_title('Summary  (green = best)', fontsize=12, color=TXT, pad=10)

plt.savefig('comparison_table.png', dpi=150, bbox_inches='tight', facecolor=BG)
print("\nPlot saved → comparison_table.png")