import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
from copy import deepcopy
from tqdm import tqdm
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

# ==============================================================================
# 1. CONFIGURAÇÃO
# ==============================================================================

BASE_IMG_DIR  = 'data/raw/isic_2024/images_organized'
PATH_GT       = 'data/labels/isic_2024_gt.csv'
PATH_METADATA = 'data/labels/isic_2024_metadata.csv'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executando em: {device}")

NUM_WORKERS        = 4
PERSISTENT_WORKERS = True
PREFETCH_FACTOR    = 2

IMG_SIZE           = 384
BATCH_SIZE         = 16
SEED               = 42
NUM_EPOCHS_STAGE_1 = 7
LR_STAGE_1         = 1e-4
K_HEADS            = 10
EPOCHS_HEAD        = 8
NUM_CLASSES        = 2
N_FOLDS            = 5   # número de folds — fiel ao texto do TCC

# ==============================================================================
# 2. FUNÇÕES AUXILIARES
# ==============================================================================

def load_and_merge_data(path_gt, path_metadata, base_img_dir):
    print("--- Carregando Datasets ---")
    try:
        df_gt = pd.read_csv(path_gt)
        if 'isic_id' not in df_gt.columns:
            df_gt = pd.read_csv(path_gt, sep=';')
    except Exception as e:
        raise ValueError(f"Erro GT: {e}")

    try:
        df_meta = pd.read_csv(path_metadata, low_memory=False)
        if 'isic_id' not in df_meta.columns:
            df_meta = pd.read_csv(path_metadata, sep=';', low_memory=False)
    except Exception as e:
        raise ValueError(f"Erro Metadata: {e}")

    df_merged = pd.merge(df_meta, df_gt[['isic_id', 'malignant']], on='isic_id', how='inner')

    if 'patient_id' not in df_merged.columns:
        raise KeyError("Falta patient_id")

    def create_optimized_path(isic_id, base_dir):
        return os.path.join(base_dir, isic_id[5:7], f"{isic_id}.jpg")

    df_merged['image_path'] = df_merged['isic_id'].apply(
        lambda x: create_optimized_path(x, base_img_dir)
    )
    df_merged = df_merged.rename(columns={'malignant': 'target'})
    print(f"Total: {len(df_merged)}")
    return df_merged


class ISICDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df        = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            image = Image.open(row['image_path']).convert('RGB')
        except Exception:
            image = Image.new('RGB', (IMG_SIZE, IMG_SIZE))
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(row['target'], dtype=torch.long)


def remix_data(x, y, alpha=1.0, tau=0.5):
    lam       = np.random.beta(alpha, alpha) if alpha > 0 else 1
    index     = torch.randperm(x.size(0)).to(device)
    mixed_x   = lam * x + (1 - lam) * x[index]
    y_a, y_b  = y, y[index]
    lam_vec   = torch.ones(x.size(0), device=device) * lam
    mask      = (y_a == 0) & (y_b == 1) & (lam_vec > tau)
    lam_vec[mask] = 0.0
    return mixed_x, y_a, y_b, lam_vec


def remix_criterion(criterion, pred, y_a, y_b, lam_vec):
    return torch.mean(lam_vec * criterion(pred, y_a) + (1 - lam_vec) * criterion(pred, y_b))


def setup_transforms():
    MEAN = [0.485, 0.456, 0.406]
    STD  = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    return train_tf, val_tf


def build_model():
    model = models.efficientnet_v2_s(
        weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
    )
    model.classifier[1] = torch.nn.Linear(
        model.classifier[1].in_features, NUM_CLASSES
    )
    return model.to(device)


# ==============================================================================
# 3. STAGE 1 — FINE-TUNING GLOBAL
# ==============================================================================

def train_one_epoch(model, loader, optimizer, criterion, scaler, scheduler):
    model.train()
    total_loss, n = 0.0, 0
    pbar = tqdm(loader, desc="  Treinando", unit="batch", leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        with autocast():
            mixed, y_a, y_b, lam_vec = remix_data(images, labels)
            out  = model(mixed)
            loss = remix_criterion(criterion, out, y_a, y_b, lam_vec)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * images.size(0)
        n          += images.size(0)
        pbar.set_postfix(Loss=f"{total_loss / n:.4f}")
    scheduler.step()
    return total_loss / n


# ==============================================================================
# 4. STAGE 2 — BTM
# ==============================================================================

def run_btm(model, train_df, val_tf):
    for param in model.parameters():
        param.requires_grad = False
    model.classifier[1].weight.requires_grad = True
    model.classifier[1].bias.requires_grad   = True

    df_neg      = train_df[train_df['target'] == 0]
    df_pos      = train_df[train_df['target'] == 1]
    n_pos       = len(df_pos)
    init_state  = deepcopy(model.classifier[1].state_dict())
    trained_heads = []
    model.eval()

    print(f"  BTM: treinando {K_HEADS} heads...")
    for k in range(K_HEADS):
        df_neg_sample = df_neg.sample(n=n_pos, replace=False, random_state=SEED + k)
        df_balanced   = pd.concat([df_pos, df_neg_sample]).sample(
            frac=1, random_state=SEED + k
        ).reset_index(drop=True)

        loader = DataLoader(
            ISICDataset(df_balanced, transform=val_tf),
            batch_size=BATCH_SIZE, shuffle=True,
            num_workers=NUM_WORKERS, pin_memory=True,
            persistent_workers=PERSISTENT_WORKERS,
            prefetch_factor=PREFETCH_FACTOR,
        )

        model.classifier[1].load_state_dict(init_state)
        opt_head   = torch.optim.AdamW(model.classifier[1].parameters(), lr=1e-3)
        scaler_btm = GradScaler()

        for _ in range(EPOCHS_HEAD):
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                opt_head.zero_grad()
                with autocast():
                    loss = torch.nn.functional.cross_entropy(model(images), labels)
                scaler_btm.scale(loss).backward()
                scaler_btm.step(opt_head)
                scaler_btm.update()

        trained_heads.append(deepcopy(model.classifier[1].state_dict()))
        print(f"    Head {k+1}/{K_HEADS} ok.")

    # Merge: média aritmética dos K classificadores
    final_dict = deepcopy(trained_heads[0])
    for key in final_dict:
        for i in range(1, len(trained_heads)):
            final_dict[key] += trained_heads[i][key]
        final_dict[key] /= len(trained_heads)
    model.classifier[1].load_state_dict(final_dict)

    # Descongela backbone para o próximo fold
    for param in model.parameters():
        param.requires_grad = True

    return model


# ==============================================================================
# 5. AVALIAÇÃO COM TTA
# ==============================================================================

def evaluate_with_tta(model, val_loader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="  Validando (TTA)", leave=False):
            images = images.to(device, non_blocking=True)
            with autocast():
                prob_orig = torch.softmax(model(images), dim=1)[:, 1]
                prob_flip = torch.softmax(
                    model(torch.flip(images, dims=[3])), dim=1
                )[:, 1]
                prob_final = (prob_orig + prob_flip) / 2
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(prob_final.cpu().numpy())
    return np.array(y_true), np.array(y_pred)


# ==============================================================================
# 6. LOOP PRINCIPAL — K-FOLD REAL
# ==============================================================================

def main():
    torch.multiprocessing.set_start_method('spawn', force=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df                  = load_and_merge_data(PATH_GT, PATH_METADATA, BASE_IMG_DIR)
    train_tf, val_tf    = setup_transforms()
    criterion           = torch.nn.CrossEntropyLoss(reduction='none')

    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    fold_aurocs = []
    fold_paucs  = []

    # Acumuladores para curva ROC global (todos os folds juntos)
    all_y_true  = []
    all_y_pred  = []

    loader_kwargs = dict(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=PERSISTENT_WORKERS,
        prefetch_factor=PREFETCH_FACTOR,
    )

    # -------------------------------------------------------------------------
    # Itera sobre TODOS os folds — isso é o k-fold de verdade
    # -------------------------------------------------------------------------
    for fold, (train_idx, val_idx) in enumerate(
        skf.split(df, df['target'], df['patient_id'])
    ):
        print(f"\n{'='*60}")
        print(f"  FOLD {fold + 1} / {N_FOLDS}")
        print(f"{'='*60}")

        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df   = df.iloc[val_idx].reset_index(drop=True)

        train_loader = DataLoader(
            ISICDataset(train_df, train_tf), shuffle=True, **loader_kwargs
        )
        val_loader = DataLoader(
            ISICDataset(val_df, val_tf), shuffle=False, **loader_kwargs
        )

        # Stage 1 — fine-tuning global
        model     = build_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR_STAGE_1)
        scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS_STAGE_1)
        scaler    = GradScaler()

        loss_history = []
        for epoch in range(NUM_EPOCHS_STAGE_1):
            epoch_loss = train_one_epoch(
                model, train_loader, optimizer, criterion, scaler, scheduler
            )
            loss_history.append(epoch_loss)
            print(f"  Época {epoch+1}/{NUM_EPOCHS_STAGE_1} — loss: {epoch_loss:.4f}")

        np.save(f"train_loss_fold{fold+1}.npy", np.array(loss_history))
        torch.save(model.state_dict(), f"stage1_fold{fold+1}.pth")

        # Stage 2 — BTM
        model = run_btm(model, train_df, val_tf)

        # Avaliação com TTA
        y_true, y_pred = evaluate_with_tta(model, val_loader)

        # Salva arrays do fold para plots individuais se necessário
        np.save(f"y_true_fold{fold+1}.npy", y_true)
        np.save(f"y_pred_fold{fold+1}.npy", y_pred)

        # Métricas do fold
        auroc = roc_auc_score(y_true, y_pred)
        pauc  = roc_auc_score(y_true, y_pred, max_fpr=0.1)

        fold_aurocs.append(auroc)
        fold_paucs.append(pauc)

        # Acumula para avaliação global
        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

        print(f"\n  Fold {fold+1} — AUROC: {auroc:.4f} | pAUC: {pauc:.4f}")

    # --------------------------------------------------------------------------
    # Resultados finais — média e desvio padrão entre folds
    # --------------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  RESULTADOS FINAIS — K-FOLD CROSS-VALIDATION")
    print(f"{'='*60}")
    print(f"  AUROC por fold : {[f'{v:.4f}' for v in fold_aurocs]}")
    print(f"  AUROC médio    : {np.mean(fold_aurocs):.4f} ± {np.std(fold_aurocs):.4f}")
    print(f"  pAUC por fold  : {[f'{v:.4f}' for v in fold_paucs]}")
    print(f"  pAUC médio     : {np.mean(fold_paucs):.4f} ± {np.std(fold_paucs):.4f}")

    # Pontos de operação clínica sobre todos os folds acumulados
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    np.save("y_true_all_folds.npy", all_y_true)
    np.save("y_pred_all_folds.npy", all_y_pred)

    fpr, tpr, thresholds = roc_curve(all_y_true, all_y_pred)

    idx_15 = np.abs(fpr - 0.15).argmin()
    idx_20 = np.abs(fpr - 0.20).argmin()

    print(f"\n  Cenário A (15% FPR):")
    print(f"    Recall   : {tpr[idx_15]*100:.2f}%")
    print(f"    Limiar τ : {thresholds[idx_15]:.4f}")

    print(f"\n  Cenário B — Alta Segurança (20% FPR):")
    print(f"    Recall   : {tpr[idx_20]*100:.2f}%")
    print(f"    Limiar τ : {thresholds[idx_20]:.4f}")

    print("\n[✓] Arquivos salvos: y_true/y_pred por fold + acumulado global.")


if __name__ == '__main__':
    main()