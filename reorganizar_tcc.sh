#!/usr/bin/env bash
# ==============================================================================
# Script de Migração — TCC ISIC Melanoma
# Uso: bash reorganizar_tcc.sh
# Executa de dentro do diretório atual do TCC (onde este script está).
# ==============================================================================
set -euo pipefail

echo "=== Criando estrutura de diretórios ==="

mkdir -p data/raw/isic_2016/{train_images,test_images,train_masks,test_masks,zips}
mkdir -p data/raw/isic_2019/images
mkdir -p data/raw/isic_2024/images_organized
mkdir -p data/labels
mkdir -p data/samples

mkdir -p src
mkdir -p notebooks
mkdir -p models/{cv_5fold,baseline_v1}
mkdir -p outputs/predictions/{cv_5fold,baseline_v1}
mkdir -p outputs/figures
mkdir -p outputs/gradcam
mkdir -p outputs/reports
mkdir -p archive
mkdir -p tools

# ==============================================================================
# DATA — Raw images (movimentação de pastas pesadas)
# ==============================================================================
echo "=== Movendo datasets de imagens ==="

# ISIC 2016
mv "2016/Isic2016/ISBI2016_ISIC_Part1_Training_Data"/* data/raw/isic_2016/train_images/ 2>/dev/null || true
mv "2016/Isic2016/ISBI2016_ISIC_Part1_Test_Data"/*     data/raw/isic_2016/test_images/  2>/dev/null || true
mv "2016/ISIC_2016_true/ISBI2016_ISIC_Part1_Training_GroundTruth"/* data/raw/isic_2016/train_masks/ 2>/dev/null || true
mv "2016/ISIC_2016_true/ISBI2016_ISIC_Part1_Test_GroundTruth"/*     data/raw/isic_2016/test_masks/  2>/dev/null || true
mv 2016/ISBI2016_ISIC_Part1_*.zip data/raw/isic_2016/zips/ 2>/dev/null || true

# ISIC 2019
mv "2019/ISIC_2019_Training_Input"/* data/raw/isic_2019/images/ 2>/dev/null || true

# ISIC 2024 — mover a pasta organizada inteira (hash buckets)
mv ISIC_2024_Training_Inputt_Organized/* data/raw/isic_2024/images_organized/ 2>/dev/null || true
mv ISIC_2024_Training_Input/ATTRIBUTION.txt data/raw/isic_2024/ 2>/dev/null || true
mv ISIC_2024_Training_Input/LICENSE.txt     data/raw/isic_2024/ 2>/dev/null || true

# ==============================================================================
# DATA — Labels (CSVs leves, versionáveis)
# ==============================================================================
echo "=== Movendo CSVs de labels ==="

mv "2016/ISIC_2016_true/ISBI2016_ISIC_Part3_Training_GroundTruth.csv" data/labels/isic_2016_train_gt.csv 2>/dev/null || true
mv "2016/ISIC_2016_true/ISBI2016_ISIC_Part3_Test_GroundTruth.csv"     data/labels/isic_2016_test_gt.csv  2>/dev/null || true
mv "2019/ISIC_2019_Training_GroundTruth.csv"  data/labels/isic_2019_gt.csv       2>/dev/null || true
mv "2019/ISIC_2019_Training_Metadata.csv"     data/labels/isic_2019_metadata.csv 2>/dev/null || true
mv ISIC_2024_Permissive_Training_GroundTruth.csv data/labels/isic_2024_gt.csv         2>/dev/null || true
mv ISIC_2024_Permissive_Training_Supplement.csv  data/labels/isic_2024_supplement.csv  2>/dev/null || true
mv metadata.csv                                  data/labels/isic_2024_metadata.csv    2>/dev/null || true

# ==============================================================================
# SRC — Scripts principais
# ==============================================================================
echo "=== Movendo código-fonte ==="

mv isic.py          src/train.py
mv TCC_Final.py     src/metrics_analysis.py
mv recalcular_cv.py src/recalculate_cv.py

# ==============================================================================
# NOTEBOOKS
# ==============================================================================
echo "=== Movendo notebooks ==="

mv "2016/EDA_ISIC_2016.ipynb"    notebooks/eda_isic_2016.ipynb 2>/dev/null || true
mv "EDA_ISIC-2019.ipynb"         notebooks/eda_isic_2019.ipynb
mv metrics_tcc_isic.ipynb        notebooks/metrics_v1.ipynb
mv metrics_tcc_isic_v2.ipynb     notebooks/metrics_v2.ipynb

# ==============================================================================
# MODELS — Checkpoints (.pth)
# ==============================================================================
echo "=== Movendo checkpoints ==="

mv stage1_fold1.pth models/cv_5fold/
mv stage1_fold2.pth models/cv_5fold/
mv stage1_fold3.pth models/cv_5fold/
mv stage1_fold4.pth models/cv_5fold/
mv stage1_fold5.pth models/cv_5fold/

mv Resultados01/stage1_backbone.pth models/baseline_v1/
mv Resultados01/stage1_highres.pth  models/baseline_v1/

# ==============================================================================
# OUTPUTS — Predictions (.npy)
# ==============================================================================
echo "=== Movendo predições ==="

# 5-fold CV predictions
for i in 1 2 3 4 5; do
    mv "y_true_fold${i}.npy"      outputs/predictions/cv_5fold/ 2>/dev/null || true
    mv "y_pred_fold${i}.npy"      outputs/predictions/cv_5fold/ 2>/dev/null || true
    mv "train_loss_fold${i}.npy"  outputs/predictions/cv_5fold/ 2>/dev/null || true
done
mv y_true_all_folds.npy  outputs/predictions/cv_5fold/ 2>/dev/null || true
mv y_pred_all_folds.npy  outputs/predictions/cv_5fold/ 2>/dev/null || true

# Baseline v1 predictions
mv Resultados01/y_true.npy             outputs/predictions/baseline_v1/ 2>/dev/null || true
mv Resultados01/y_pred_probs.npy       outputs/predictions/baseline_v1/ 2>/dev/null || true
mv Resultados01/train_loss_history.npy outputs/predictions/baseline_v1/ 2>/dev/null || true

# Global (root) — mover para cv_5fold pois são do experimento principal
mv y_true.npy       outputs/predictions/cv_5fold/ 2>/dev/null || true
mv y_pred_probs.npy outputs/predictions/cv_5fold/ 2>/dev/null || true

# ==============================================================================
# OUTPUTS — Figures (preferência para figuras_artigo/ da raiz, mais recentes)
# ==============================================================================
echo "=== Movendo figuras ==="

# Figuras do artigo (raiz — versão mais recente)
mv figuras_artigo/* outputs/figures/ 2>/dev/null || true

# Figuras do metrics_outputs
mv metrics_outputs/*.png outputs/figures/ 2>/dev/null || true
mv metrics_outputs/*.pdf outputs/figures/ 2>/dev/null || true
mv fig7_amostras_predicao.pdf outputs/figures/ 2>/dev/null || true

# Grad-CAM
mv gradcam_outputs/* outputs/gradcam/ 2>/dev/null || true

# Reports
mv metrics_outputs/sumario_tcc.txt outputs/reports/ 2>/dev/null || true

# PNGs soltos na raiz (2 arquivos)
mv *.png data/samples/ 2>/dev/null || true

# ==============================================================================
# ARCHIVE — Versões anteriores
# ==============================================================================
echo "=== Movendo arquivos para archive ==="

mv Resultados01/isic.py                    archive/baseline_v1_train.py
mv Resultados01/tcc_graficos_artigo.ipynb  archive/baseline_v1_graficos.ipynb
mv "EDA_ISIC-2019 copy.ipynb"              archive/eda_isic_2019_copy.ipynb

# ==============================================================================
# TOOLS
# ==============================================================================
mv pastas.py tools/map_structure.py

# ==============================================================================
# Limpeza — remover pastas vazias originais
# ==============================================================================
echo "=== Limpando pastas vazias ==="

rmdir "2016/Isic2016/ISBI2016_ISIC_Part1_Training_Data" 2>/dev/null || true
rmdir "2016/Isic2016/ISBI2016_ISIC_Part1_Test_Data"     2>/dev/null || true
rmdir "2016/Isic2016" 2>/dev/null || true
rmdir "2016/ISIC_2016_true/ISBI2016_ISIC_Part1_Training_GroundTruth" 2>/dev/null || true
rmdir "2016/ISIC_2016_true/ISBI2016_ISIC_Part1_Test_GroundTruth"     2>/dev/null || true
rmdir "2016/ISIC_2016_true" 2>/dev/null || true
rmdir 2016 2>/dev/null || true
rmdir "2019/ISIC_2019_Training_Input" 2>/dev/null || true
rmdir 2019 2>/dev/null || true
rmdir ISIC_2024_Training_Inputt_Organized 2>/dev/null || true
rmdir ISIC_2024_Training_Input 2>/dev/null || true
rmdir figuras_artigo 2>/dev/null || true
rmdir gradcam_outputs 2>/dev/null || true
rmdir metrics_outputs 2>/dev/null || true
rmdir Resultados01/figuras_artigo 2>/dev/null || true
rmdir Resultados01 2>/dev/null || true

echo ""
echo "=== Migração concluída! ==="
echo "Próximos passos:"
echo "  1. Atualize os caminhos em src/train.py (BASE_IMG_DIR, PATH_GT, PATH_METADATA)"
echo "  2. Revise e complete o README.md"
echo "  3. Crie o requirements.txt (pip freeze > requirements.txt)"
echo "  4. git add . && git commit -m 'refactor: reorganiza estrutura do projeto'"
