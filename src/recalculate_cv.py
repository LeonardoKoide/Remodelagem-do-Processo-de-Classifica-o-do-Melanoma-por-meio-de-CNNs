"""
Recalcula AUROC e pAUC médios a partir dos arquivos .npy de cada fold do CV.

USO:
    Coloque os arquivos no formato:
        y_true_fold0.npy, y_pred_fold0.npy
        y_true_fold1.npy, y_pred_fold1.npy
        ...
    no mesmo diretório deste script, e execute:
        python recalcular_cv.py

OU edite os caminhos abaixo na variável FOLDS_PATHS.

SAÍDA:
    - AUROC e pAUC por fold
    - AUROC e pAUC médios ± desvio-padrão
    - Texto pronto para colar na Seção 5.1 do TCC
"""

import os
import numpy as np
from sklearn.metrics import roc_curve, auc, average_precision_score

# ==============================================================================
# CONFIGURAÇÃO --- ajuste se seus arquivos têm nomes diferentes
# ==============================================================================
N_FOLDS = 6
PAUC_FPR_LIMIT = 0.10

# Tente o padrão fold0..fold4. Se seus nomes forem diferentes, edite aqui:
FOLDS_PATHS = [
    {
        "outputs\predictions\cv_5fold\y_true": f"y_true_fold{i}.npy",
        "outputs\predictions\cv_5fold\y_pred": f"y_pred_fold{i}.npy",
    }
    for i in range(N_FOLDS)
]

# ==============================================================================
# Cálculo
# ==============================================================================
def compute_metrics(y_true, y_pred):
    """Retorna AUROC, pAUC normalizado e AUPRC."""
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    auroc = auc(fpr, tpr)

    mask = fpr <= PAUC_FPR_LIMIT
    if mask.sum() < 2:
        pauc = 0.0
    else:
        pauc = auc(fpr[mask], tpr[mask]) / PAUC_FPR_LIMIT

    auprc = average_precision_score(y_true, y_pred)
    return auroc, pauc, auprc


def main():
    aurocs, paucs, auprcs = [], [], []
    print("=" * 70)
    print("RECÁLCULO DAS MÉTRICAS POR FOLD")
    print("=" * 70)
    print(f"{'Fold':<6} {'AUROC':<10} {'pAUC':<10} {'AUPRC':<10} {'N':<8} {'Pos':<6}")
    print("-" * 70)

    for i, paths in enumerate(FOLDS_PATHS):
        if not os.path.exists(paths["y_true"]) or not os.path.exists(paths["y_pred"]):
            print(f"  [!] Fold {i}: arquivos não encontrados "
                  f"({paths['y_true']}, {paths['y_pred']}). Pulando.")
            continue
        y_true = np.load(paths["y_true"]).astype(int)
        y_pred = np.load(paths["y_pred"]).astype(float)
        a, p, ap = compute_metrics(y_true, y_pred)
        aurocs.append(a); paucs.append(p); auprcs.append(ap)
        print(f"{i:<6} {a:<10.4f} {p:<10.4f} {ap:<10.4f} "
              f"{len(y_true):<8} {int(y_true.sum()):<6}")

    if not aurocs:
        print("\n[ERRO] Nenhum fold encontrado. Verifique os caminhos em FOLDS_PATHS.")
        return

    aurocs = np.array(aurocs)
    paucs = np.array(paucs)
    auprcs = np.array(auprcs)

    print("=" * 70)
    print("ESTATÍSTICAS AGREGADAS")
    print("=" * 70)
    print(f"AUROC : {aurocs.mean():.4f} ± {aurocs.std(ddof=1):.4f}    "
          f"[min: {aurocs.min():.4f}, max: {aurocs.max():.4f}]")
    print(f"pAUC  : {paucs.mean():.4f} ± {paucs.std(ddof=1):.4f}    "
          f"[min: {paucs.min():.4f}, max: {paucs.max():.4f}]")
    print(f"AUPRC : {auprcs.mean():.4f} ± {auprcs.std(ddof=1):.4f}    "
          f"[min: {auprcs.min():.4f}, max: {auprcs.max():.4f}]")
    print("=" * 70)

    # Texto pronto para colar
    print("\nTRECHO PRONTO PARA SUBSTITUIR NA SEÇÃO 5.1 DO TCC:")
    print("-" * 70)
    print(
        f"A validação cruzada estratificada de {len(aurocs)} folds "
        f"(StratifiedGroupKFold por paciente) revelou AUROC médio de "
        f"\\textbf{{{aurocs.mean():.4f} $\\pm$ {aurocs.std(ddof=1):.4f}}}, "
        f"com desempenho por fold variando entre {aurocs.min():.4f} e {aurocs.max():.4f}. "
        f"A pAUC média (FPR $\\leq$ 0,10, normalizada) atingiu "
        f"\\textbf{{{paucs.mean():.4f} $\\pm$ {paucs.std(ddof=1):.4f}}}, "
        f"e a AUPRC média foi de \\textbf{{{auprcs.mean():.4f} $\\pm$ {auprcs.std(ddof=1):.4f}}}."
    )
    print("-" * 70)


if __name__ == "__main__":
    main()
