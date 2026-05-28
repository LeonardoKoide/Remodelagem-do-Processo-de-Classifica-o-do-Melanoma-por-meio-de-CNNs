# Classificação de Melanoma em Imagens Dermatoscópicas com Deep Learning

<!-- TODO: Adicionar badge de licença, se aplicável -->

> **Trabalho de Conclusão de Curso** — [Seu Nome]
> [Nome da Universidade] · [Nome do Curso] · [Ano]
> Orientador(a): [Nome do Orientador]

## Resumo

<!-- TODO: Colar o resumo do TCC aqui (máx. ~250 palavras) -->

Este trabalho propõe um pipeline de classificação binária (benigno vs. maligno) de lesões cutâneas utilizando imagens dermatoscópicas dos datasets ISIC 2016, 2019 e 2024. O modelo baseia-se em uma EfficientNet com fine-tuning em resolução 384×384, validação cruzada estratificada por paciente (StratifiedGroupKFold, 5 folds) e Test-Time Augmentation (TTA). A avaliação utiliza cenários clínicos com limiares controlados por FPR.

## Estrutura do Repositório

```
.
├── data/
│   ├── raw/              # Imagens originais ISIC (não versionadas — ver instruções)
│   ├── labels/           # CSVs de ground-truth e metadados
│   └── samples/          # Amostras para demonstração
│
├── src/
│   ├── train.py           # Pipeline de treino: EfficientNet + 5-Fold CV + TTA
│   ├── metrics_analysis.py # Geração de figuras e métricas finais
│   └── recalculate_cv.py   # Recálculo de AUROC/pAUC por fold
│
├── notebooks/
│   ├── eda_isic_2016.ipynb  # Análise exploratória — ISIC 2016
│   ├── eda_isic_2019.ipynb  # Análise exploratória — ISIC 2019
│   ├── metrics_v1.ipynb     # Visualização de métricas (v1)
│   └── metrics_v2.ipynb     # Visualização de métricas (v2)
│
├── models/               # Checkpoints salvos (não versionados)
├── outputs/
│   ├── figures/           # Figuras do artigo (PDF + PNG)
│   ├── gradcam/           # Mapas de ativação Grad-CAM
│   ├── predictions/       # Arrays .npy (não versionados)
│   └── reports/           # Resumos textuais de métricas
│
├── archive/              # Versões anteriores de scripts (referência)
└── tools/                # Utilitários auxiliares
```

## Datasets

| Dataset | Imagens | Classes | Fonte |
|---------|---------|---------|-------|
| ISIC 2016 | 1.279 | Benigno / Maligno + Segmentação | [ISIC Archive](https://www.isic-archive.com/) |
| ISIC 2019 | 25.331 | 8 categorias diagnósticas | [ISIC Challenge 2019](https://challenge.isic-archive.com/landing/2019/) |
| ISIC 2024 | ~400k | Benigno / Maligno | [ISIC Challenge 2024](https://challenge.isic-archive.com/landing/2024/) |

### Como obter os dados

Os dados brutos **não estão incluídos neste repositório** devido ao tamanho. Para reproduzir:

1. Baixe os datasets das fontes acima
2. Extraia as imagens em `data/raw/` seguindo a estrutura documentada
3. Os CSVs de labels já estão versionados em `data/labels/`

<!-- TODO: Adicionar links diretos de download, se permitido pela licença -->

## Instalação

```bash
# Clone o repositório
git clone https://github.com/<seu-usuario>/tcc-isic-melanoma.git
cd tcc-isic-melanoma

# Crie o ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Instale as dependências
pip install -r requirements.txt
```

## Uso

### Treino

```bash
python src/train.py
```

<!-- TODO: Documentar argumentos CLI, se houver -->

### Geração de Métricas e Figuras

```bash
python src/metrics_analysis.py
python src/recalculate_cv.py
```

## Resultados Principais

<!-- TODO: Preencher com os resultados finais do TCC -->

| Métrica | Valor |
|---------|-------|
| AUROC | 0.9252 |
| pAUC (FPR ≤ 0.10) | 0.4688 |
| Recall — Cenário A (FPR ≤ 15%) | 87.23% |
| Recall — Cenário B (FPR ≤ 20%) | 89.36% |

### Figuras

| | |
|:---:|:---:|
| ![ROC Curve](outputs/figures/fig1_roc_curve.png) | ![pAUC Zoom](outputs/figures/fig2_pauc_zoom.png) |
| Curva ROC | pAUC (zoom FPR ≤ 0.10) |

<!-- TODO: Adicionar mais figuras conforme necessário -->

## Tecnologias

- **Linguagem:** Python 3.10+
- **Framework:** PyTorch + torchvision
- **Modelo:** EfficientNet-B3 (transfer learning, resolução 384×384)
- **Validação:** StratifiedGroupKFold (5 folds, agrupado por paciente)
- **Métricas:** scikit-learn (AUROC, pAUC, AUPRC, Precision-Recall)
- **Visualização:** Matplotlib, Grad-CAM

## Licença

<!-- TODO: Definir licença (MIT, Apache 2.0, etc.) -->

Os datasets ISIC possuem licenças próprias — consulte os arquivos `ATTRIBUTION.txt` e `LICENSE.txt` em `data/raw/`.

## Citação

<!-- TODO: Adicionar referência BibTeX do TCC após defesa -->

```bibtex
@thesis{seusobrenome2026,
  title  = {Remodelagem do Processo de Classificação do Melanoma por meio de CNNs},
  author = {Leonardo Fila Koide,Matheus Cezario Paconio de Souza,João Gabriel da Costa Pereira. },
  school = {PUC-SP},
  year   = {2026},
  type   = {Trabalho de Conclusão de Curso}
}
```
