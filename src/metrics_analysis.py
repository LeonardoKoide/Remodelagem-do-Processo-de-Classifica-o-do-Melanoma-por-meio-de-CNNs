"""
==============================================================================
ANÁLISE VISUAL DE MÉTRICAS — TCC ISIC 2024
==============================================================================
Gera e salva:
  1. Matriz de Confusão para os Cenários A (FPR ≤ 15%) e B (FPR ≤ 20%)
  2. Curva Precision-Recall com destaque nos pontos de operação dos Cenários

Uso:
  - Cole as listas `y_true` e `y_pred_probs` geradas por evaluate_model_with_tta
  - Execute: python metrics_analysis.py
  - As figuras serão salvas em ./metrics_outputs/
==============================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    average_precision_score,
    ConfusionMatrixDisplay,
)

OUTPUT_DIR = "outputs\\figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================================================================
# [SUBSTITUA AQUI] — Carregue os arrays reais do seu evaluate_model_with_tta
# ==============================================================================
# Exemplo de uso com dados reais:
#
#   import numpy as np
y_true        = np.load("y_true.npy")        # shape: (N,) — 0 ou 1
y_pred_probs  = np.load("y_pred_probs.npy")  # shape: (N,) — float [0,1]
#
# Para gerar durante o treinamento, adicione ao final de evaluate_model_with_tta:
np.save("y_true.npy",       np.array(y_true))
np.save("y_pred_probs.npy", np.array(y_pred_probs))
#
# Por hora, usamos dados simulados para validar os plots:

# ==============================================================================

# ==============================================================================
# 1. CALCULA LIMIARES DOS CENÁRIOS A e B
# ==============================================================================

fpr_arr, tpr_arr, thresholds = roc_curve(y_true, y_pred_probs)

# Cenário A: FPR ≤ 15% (equilibrado)
idx_A = np.abs(fpr_arr - 0.15).argmin()
threshold_A = thresholds[idx_A]
recall_A    = tpr_arr[idx_A]

# Cenário B: FPR ≤ 20% (alta segurança / long tail)
idx_B = np.abs(fpr_arr - 0.20).argmin()
threshold_B = thresholds[idx_B]
recall_B    = tpr_arr[idx_B]

print("=" * 55)
print(f"CENÁRIO A (Equilibrado  | FPR ≤ 15%)")
print(f"  Limiar   : {threshold_A:.4f}")
print(f"  Recall   : {recall_A * 100:.2f}%")
print(f"  FPR real : {fpr_arr[idx_A] * 100:.2f}%")
print("-" * 55)
print(f"CENÁRIO B (Alta Segurança | FPR ≤ 20%)")
print(f"  Limiar   : {threshold_B:.4f}")
print(f"  Recall   : {recall_B * 100:.2f}%")
print(f"  FPR real : {fpr_arr[idx_B] * 100:.2f}%")
print("=" * 55)


def binarize(probs: np.ndarray, threshold: float) -> np.ndarray:
    return (probs >= threshold).astype(int)


def cm_stats(cm: np.ndarray) -> dict:
    """Extrai métricas da matriz de confusão 2×2."""
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=precision, recall=recall,
                f1=f1, specificity=specificity)


# ==============================================================================
# 2. FIGURA 1 — MATRIZES DE CONFUSÃO LADO A LADO
# ==============================================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.patch.set_facecolor("#0f1117")

scenario_configs = [
    {"label": "A",  "title": "Cenário A — Equilibrado\n(FPR ≤ 15%)",
     "threshold": threshold_A, "recall": recall_A, "fpr_idx": idx_A,
     "color": "#4e9af1", "fpr_val": fpr_arr[idx_A]},
    {"label": "B",  "title": "Cenário B — Alta Segurança\n(FPR ≤ 20%)",
     "threshold": threshold_B, "recall": recall_B, "fpr_idx": idx_B,
     "color": "#e85d04", "fpr_val": fpr_arr[idx_B]},
]

for ax, cfg in zip(axes, scenario_configs):
    y_pred_bin = binarize(y_pred_probs, cfg["threshold"])
    cm_val     = confusion_matrix(y_true, y_pred_bin)
    stats      = cm_stats(cm_val)

    # Plot da matriz
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm_val,
        display_labels=["Benigno", "Maligno"]
    )
    disp.plot(
        ax=ax,
        colorbar=False,
        cmap="Blues",
        values_format="d",
    )

    # Estilo do eixo
    ax.set_title(cfg["title"], color="white", fontsize=13,
                 fontweight="bold", pad=14)
    ax.set_xlabel("Predito", color="#aaaaaa", fontsize=11)
    ax.set_ylabel("Real", color="#aaaaaa", fontsize=11)
    ax.tick_params(colors="#cccccc")
    for spine in ax.spines.values():
        spine.set_edgecolor(cfg["color"])
        spine.set_linewidth(2)

    # Textos dos quadrantes com cor de destaque
    for text in disp.text_.ravel():
        text.set_color("white")
        text.set_fontsize(18)
        text.set_fontweight("bold")

    # Anotações de métricas abaixo da matriz
    metrics_text = (
        f"Limiar: {cfg['threshold']:.4f}  |  "
        f"Recall: {stats['recall']*100:.1f}%  |  "
        f"Precision: {stats['precision']*100:.1f}%\n"
        f"Specificity: {stats['specificity']*100:.1f}%  |  "
        f"F1-Score: {stats['f1']:.4f}  |  "
        f"FPR: {cfg['fpr_val']*100:.1f}%"
    )
    ax.text(
        0.5, -0.18, metrics_text,
        transform=ax.transAxes, ha="center", va="top",
        fontsize=9.5, color="#dddddd",
        bbox=dict(boxstyle="round,pad=0.5",
                  facecolor="#1c1c2e", edgecolor=cfg["color"], linewidth=1.2)
    )

    # Label TP / FP / FN / TN manualmente
    labels_map = {
        (0, 0): ("TN", "#2ca02c"),  (0, 1): ("FP", "#d62728"),
        (1, 0): ("FN", "#d62728"),  (1, 1): ("TP", "#2ca02c"),
    }
    for (row, col), (lbl, color) in labels_map.items():
        ax.text(col + 0.48, row - 0.35, lbl,
                transform=ax.transData, ha="right", va="top",
                fontsize=9, color=color, alpha=0.85,
                fontweight="bold")

fig.suptitle(
    "Matrizes de Confusão — Cenários de Operação Clínica",
    color="white", fontsize=15, fontweight="bold", y=1.01
)
plt.tight_layout(rect=[0, 0.05, 1, 1])
cm_out = os.path.join(OUTPUT_DIR, "confusion_matrices.png")
plt.savefig(cm_out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"[✓] Matrizes de confusão salvas: {cm_out}")


# ==============================================================================
# 3. FIGURA 2 — CURVA PRECISION-RECALL
# ==============================================================================

precision_arr, recall_arr, pr_thresholds = precision_recall_curve(y_true, y_pred_probs)
ap_score = average_precision_score(y_true, y_pred_probs)

# Encontra pontos da curva PR correspondentes aos limiares dos cenários
def find_pr_point(threshold: float):
    """Encontra o ponto (recall, precision) mais próximo do limiar dado."""
    diffs = np.abs(pr_thresholds - threshold)
    idx   = diffs.argmin()
    return recall_arr[idx], precision_arr[idx], idx

r_A, p_A, idx_pr_A = find_pr_point(threshold_A)
r_B, p_B, idx_pr_B = find_pr_point(threshold_B)

# Baseline (proporção de positivos — classificador aleatório)
baseline = y_true.mean()

fig, ax = plt.subplots(figsize=(10, 7))
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#0f1117")

# Curva principal
ax.plot(recall_arr, precision_arr,
        color="#4cc9f0", linewidth=2.5,
        label=f"EfficientNetV2-S + BTM + TTA  (AP = {ap_score:.4f})")

# Baseline
ax.axhline(y=baseline, color="#666666", linestyle="--", linewidth=1.2,
           label=f"Baseline Aleatório (P = {baseline:.3f})")

# Ponto Cenário A
ax.scatter(r_A, p_A, s=180, zorder=6, color="#4e9af1",
           edgecolors="white", linewidths=1.5)
ax.annotate(
    f"Cenário A\nLimiar={threshold_A:.3f}\nP={p_A:.3f} | R={r_A:.3f}",
    xy=(r_A, p_A), xytext=(r_A - 0.22, p_A + 0.08),
    fontsize=9, color="#4e9af1",
    arrowprops=dict(arrowstyle="->", color="#4e9af1", lw=1.5),
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f1117",
              edgecolor="#4e9af1", linewidth=1.2),
)

# Ponto Cenário B
ax.scatter(r_B, p_B, s=180, zorder=6, color="#e85d04",
           edgecolors="white", linewidths=1.5)
ax.annotate(
    f"Cenário B\nLimiar={threshold_B:.3f}\nP={p_B:.3f} | R={r_B:.3f}",
    xy=(r_B, p_B), xytext=(r_B + 0.04, p_B - 0.10),
    fontsize=9, color="#e85d04",
    arrowprops=dict(arrowstyle="->", color="#e85d04", lw=1.5),
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f1117",
              edgecolor="#e85d04", linewidth=1.2),
)

# Destaque zona de alta recall (Long Tail Zone)
ax.axvspan(0.75, 1.0, alpha=0.07, color="#e85d04",
           label="Zona Long Tail (Recall ≥ 75%)")
ax.text(0.77, ax.get_ylim()[0] + 0.02 if ax.get_ylim()[0] > 0 else 0.02,
        "← Long Tail Zone →",
        color="#e85d04", fontsize=8, alpha=0.7)

# Estilo
ax.set_xlabel("Recall (Sensibilidade)", color="#cccccc", fontsize=12)
ax.set_ylabel("Precision (Valor Preditivo Positivo)", color="#cccccc", fontsize=12)
ax.set_title(
    "Curva Precision-Recall — Cenários de Operação Clínica\n"
    "Foco na Cauda Longa (Long Tail) do ISIC 2024",
    color="white", fontsize=13, fontweight="bold"
)
ax.tick_params(colors="#cccccc")
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([0, 1.05])
for spine in ax.spines.values():
    spine.set_edgecolor("#333355")

legend = ax.legend(fontsize=9.5, loc="upper right",
                   facecolor="#1c1c2e", edgecolor="#333355",
                   labelcolor="white")

# Grid sutil
ax.grid(True, color="#222244", linewidth=0.6, alpha=0.6)

# Caixa de sumário de métricas
summary = (
    f"Average Precision (AP): {ap_score:.4f}\n"
    f"Cenário A  →  Recall: {r_A*100:.1f}%  |  Precision: {p_A*100:.1f}%\n"
    f"Cenário B  →  Recall: {r_B*100:.1f}%  |  Precision: {p_B*100:.1f}%"
)
ax.text(
    0.02, 0.08, summary,
    transform=ax.transAxes, fontsize=8.5, color="#dddddd", va="bottom",
    bbox=dict(boxstyle="round,pad=0.6", facecolor="#0d0d1e",
              edgecolor="#4cc9f0", linewidth=1.2, alpha=0.92)
)

plt.tight_layout()
pr_out = os.path.join(OUTPUT_DIR, "precision_recall_curve.png")
plt.savefig(pr_out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"[✓] Curva Precision-Recall salva: {pr_out}")


# ==============================================================================
# 4. SUMÁRIO FINAL NO TERMINAL
# ==============================================================================
print("\n" + "=" * 55)
print("SUMÁRIO PARA O TCC")
print("=" * 55)
for cfg in scenario_configs:
    y_pred_bin = binarize(y_pred_probs, cfg["threshold"])
    cm_val     = confusion_matrix(y_true, y_pred_bin)
    stats      = cm_stats(cm_val)
    print(f"\nCENÁRIO {cfg['label']} (FPR ≤ {int(cfg['fpr_val']*100)+5}%):")
    print(f"  TP={stats['tp']:5d}  FP={stats['fp']:5d}")
    print(f"  FN={stats['fn']:5d}  TN={stats['tn']:5d}")
    print(f"  Recall (Sensib.): {stats['recall']*100:.2f}%")
    print(f"  Precision (VPP) : {stats['precision']*100:.2f}%")
    print(f"  Specificity     : {stats['specificity']*100:.2f}%")
    print(f"  F1-Score        : {stats['f1']:.4f}")
print("=" * 55)