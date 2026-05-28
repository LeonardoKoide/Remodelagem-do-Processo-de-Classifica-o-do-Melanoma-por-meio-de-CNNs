import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from copy import deepcopy
from tqdm import tqdm
from torch.cuda.amp import GradScaler, autocast 
from torch.optim.lr_scheduler import CosineAnnealingLR 

# ==============================================================================
# 1. CONFIGURAÇÃO DE HARDWARE E HIPERPARÂMETROS (V2 - High Res)
# ==============================================================================

# --- Caminhos ---
BASE_IMG_DIR = r'C:\Users\Desktop\Desktop\Faculdade\Tcc\ISIC_2024_Training_Inputt_Organized'
PATH_GT = r'C:\Users\Desktop\Desktop\Faculdade\Tcc\ISIC_2024_Permissive_Training_GroundTruth.csv'
PATH_METADATA = r'C:\Users\Desktop\Desktop\Faculdade\Tcc\metadata.csv' 

# Detecta GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executando em: {device}")

# --- Otimização de Sistema (Mantido do Sucesso Anterior) ---
NUM_WORKERS = 4          # Sweet spot para Ryzen 5700X no Windows
PERSISTENT_WORKERS = True # Evita recriação de processos (Gargalo do Windows)
PREFETCH_FACTOR = 2      # Mantém a fila da GPU cheia

# --- Hiperparâmetros do Modelo (AJUSTE PARA PERFORMANCE MAXIMIZADA) ---

IMG_SIZE = 384       
# MUDANÇA CRÍTICA: De 224 para 384. 
# Dermatoscopia depende de textura fina. Aumentar a resolução permite que a 
# EfficientNet veja bordas irregulares e glóbulos que se perdem em 224px.

BATCH_SIZE = 16      
# AJUSTE DE SEGURANÇA: Reduzido de 32 para 16.
# Imagens 384x384 ocupam ~3x mais VRAM que 224x224. 
# Se sua GPU tiver mais de 12GB de VRAM, pode tentar subir para 24.

SEED = 42            
NUM_EPOCHS_STAGE_1 = 7  
LR_STAGE_1 = 1e-4       

# --- BTM (Balanced Training Merging) ---
K_HEADS = 10 
EPOCHS_HEAD = 8 
NUM_CLASSES = 2 

# ==============================================================================
# 2. FUNÇÕES AUXILIARES
# ==============================================================================

def load_and_merge_data(path_gt, path_metadata, base_img_dir):
    """Carrega CSVs e cria caminhos."""
    print("--- Carregando Datasets ---")
    try:
        df_gt = pd.read_csv(path_gt); sep_gt = ','
        if 'isic_id' not in df_gt.columns: df_gt = pd.read_csv(path_gt, sep=';')
    except Exception as e: raise ValueError(f"Erro GT: {e}")
        
    try:
        df_meta = pd.read_csv(path_metadata, low_memory=False)
        if 'isic_id' not in df_meta.columns: df_meta = pd.read_csv(path_metadata, sep=';', low_memory=False)
    except Exception as e: raise ValueError(f"Erro Metadata: {e}")

    df_merged = pd.merge(df_meta, df_gt[['isic_id', 'malignant']], on='isic_id', how='inner')
    
    if 'patient_id' not in df_merged.columns: raise KeyError("Falta patient_id")
    
    # Otimização de string
    def create_optimized_path(isic_id, base_dir):
        return os.path.join(base_dir, isic_id[5:7], f"{isic_id}.jpg")

    df_merged['image_path'] = df_merged['isic_id'].apply(lambda x: create_optimized_path(x, base_img_dir))
    df_merged = df_merged.rename(columns={'malignant': 'target'}) 
    print(f"Total: {len(df_merged)}")
    return df_merged

class ISICDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform
        self.img_size = IMG_SIZE
        
    def __len__(self): return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            image = Image.open(row['image_path']).convert('RGB')
        except:
            image = Image.new('RGB', (self.img_size, self.img_size))
            
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(row['target'], dtype=torch.long)

def remix_data(x, y, alpha=1.0, tau=0.5):
    """Augmentation avançada: Remix (Mistura com proteção de label)."""
    if alpha > 0: lam = np.random.beta(alpha, alpha)
    else: lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    lam_vec = torch.ones(batch_size, device=device) * lam
    
    mask = (y_a == 0) & (y_b == 1) & (lam_vec > tau)
    lam_vec[mask] = 0.0 
    return mixed_x, y_a, y_b, lam_vec

def remix_criterion(criterion, pred, y_a, y_b, lam_vec):
    return torch.mean(lam_vec * criterion(pred, y_a) + (1 - lam_vec) * criterion(pred, y_b))

def setup_transforms():
    """Agora usando IMG_SIZE = 384"""
    MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    
    IMAGE_TRANSFORMS = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), # Resize maior
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(), # Adicionei Vertical Flip (útil em pele)
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.1, contrast=0.1), # Leve variação de cor
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    VAL_TRANSFORMS = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    return IMAGE_TRANSFORMS, VAL_TRANSFORMS

# ==============================================================================
# 3. TREINAMENTO E VALIDAÇÃO COM TTA
# ==============================================================================

def train_model(model, train_loader, optimizer, criterion, scaler, num_epochs, scheduler):
    model.train()
    
    epoch_losses = [] # LISTA ADICIONADA PARA GUARDAR A LOSS
    
    for epoch in range(num_epochs):
        total_loss = 0
        samples_processed = 0 
        pbar = tqdm(train_loader, desc=f"Epoca {epoch+1}/{num_epochs}", unit="batch")
        
        for images, labels in pbar:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            
            with autocast():
                mixed_images, y_a, y_b, lam_vec = remix_data(images, labels)
                outputs = model(mixed_images)
                loss = remix_criterion(criterion, outputs, y_a, y_b, lam_vec)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item() * images.size(0)
            samples_processed += images.size(0)
            pbar.set_postfix(Loss=f"{total_loss / samples_processed:.4f}")
            
        scheduler.step()
        
        # CÁLCULO E SALVAMENTO DA LOSS DA ÉPOCA
        epoch_mean_loss = total_loss / samples_processed
        epoch_losses.append(epoch_mean_loss)
        
    return epoch_losses # RETORNO ADICIONADO

def run_btm(model, train_df, k_heads, epochs_head, val_transforms):
    # Congela Backbone
    for name, param in model.named_parameters():
        param.requires_grad = False
        if 'classifier.1' in name: param.requires_grad = True

    df_neg = train_df[train_df['target'] == 0]
    df_pos = train_df[train_df['target'] == 1]
    n_pos = len(df_pos)
    trained_heads = [] 
    
    initial_state = deepcopy(model.classifier[1].state_dict())
    model.eval()
    
    print(f"\n--- Iniciando BTM ({k_heads} Heads) ---")
    for k in range(k_heads):
        # Cria subset balanceado
        df_neg_sample = df_neg.sample(n=n_pos, replace=False, random_state=SEED+k)
        df_balanced = pd.concat([df_pos, df_neg_sample]).sample(frac=1, random_state=SEED+k).reset_index(drop=True)
        
        btm_loader = DataLoader(ISICDataset(df_balanced, transform=val_transforms), 
                                batch_size=BATCH_SIZE, shuffle=True, 
                                num_workers=NUM_WORKERS, pin_memory=True,
                                persistent_workers=PERSISTENT_WORKERS, prefetch_factor=PREFETCH_FACTOR)
        
        model.classifier[1].load_state_dict(initial_state) 
        optimizer_head = torch.optim.AdamW(model.classifier[1].parameters(), lr=1e-3)
        scaler_btm = GradScaler()
        
        for _ in range(epochs_head):
            for images, labels in btm_loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                optimizer_head.zero_grad()
                with autocast():
                    outputs = model(images)
                    loss = torch.nn.functional.cross_entropy(outputs, labels)
                scaler_btm.scale(loss).backward()
                scaler_btm.step(optimizer_head)
                scaler_btm.update()
                
        trained_heads.append(deepcopy(model.classifier[1].state_dict()))
        print(f"Head {k+1} ok.")

    # Merge Weights
    if trained_heads:
        final_dict = deepcopy(trained_heads[0])
        for key in final_dict.keys():
            for i in range(1, len(trained_heads)): final_dict[key] += trained_heads[i][key]
            final_dict[key] /= len(trained_heads)
        model.classifier[1].load_state_dict(final_dict)
    return model

def evaluate_model_with_tta(model, val_loader):
    """
    Avaliação SOTA usando Test Time Augmentation (TTA).
    Faz inferência na imagem normal e na imagem flipada e tira a média.
    """
    y_true = []
    y_pred_probs = []
    model.eval()
    
    print(f"\n--- Avaliação Final (Resolução {IMG_SIZE}px + TTA 2x) ---")
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validando com TTA"):
            images = images.to(device, non_blocking=True)
            
            with autocast():
                # 1. Inferência Normal
                out_orig = model(images)
                prob_orig = torch.softmax(out_orig, dim=1)[:, 1]
                
                # 2. Inferência Flip Horizontal (TTA)
                # dims=[3] flipa a largura da imagem (Batch, Channel, Height, Width)
                images_flip = torch.flip(images, dims=[3]) 
                out_flip = model(images_flip)
                prob_flip = torch.softmax(out_flip, dim=1)[:, 1]
                
                # Média das probabilidades (Ensemble no tempo de teste)
                prob_final = (prob_orig + prob_flip) / 2
            
            y_true.extend(labels.cpu().numpy())
            y_pred_probs.extend(prob_final.cpu().numpy())
            
    # BLOCO ADICIONADO: SALVANDO ARRAYS PARA OS GRÁFICOS
    np.save("y_true.npy", np.array(y_true))
    np.save("y_pred_probs.npy", np.array(y_pred_probs))
    print("\n[✓] Arquivos y_true.npy e y_pred_probs.npy salvos na pasta raiz do projeto!")

    # Métricas Globais
    auc = roc_auc_score(y_true, y_pred_probs)
    pauc = roc_auc_score(y_true, y_pred_probs, max_fpr=0.1, average='weighted')
    
    # --- ANÁLISE DE SEGURANÇA (Safety Check para TCC) ---
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs)
    
    # TESTE ESTRATÉGICO: Vamos testar dois pontos de operação para o TCC
    # Cenário A: Conservador (15% de falso alarme)
    idx_15 = np.abs(fpr - 0.15).argmin()
    
    # Cenário B: Alta Segurança (20% de falso alarme - Foco em Recall/Long Tail)
    idx_20 = np.abs(fpr - 0.20).argmin()

    print(f"\nRESULTADOS FINAIS:")
    print(f"AUROC Global      : {auc:.4f}")
    print(f"pAUC (High Spec)  : {pauc:.4f}")
    print("-" * 30)
    
    print(f"CENÁRIO A (Equilibrado - 15% FPR):")
    print(f"Recall: {tpr[idx_15]*100:.2f}% | Threshold: {thresholds[idx_15]:.4f}")
    
    print(f"\nCENÁRIO B (Alta Segurança - 20% FPR - Recomendado para Long Tail):")
    print(f"Recall: {tpr[idx_20]*100:.2f}% | Threshold: {thresholds[idx_20]:.4f}")
    print("-" * 50)

# ==============================================================================
# 4. MAIN
# ==============================================================================
def main():
    torch.multiprocessing.set_start_method('spawn', force=True)
    torch.manual_seed(SEED); np.random.seed(SEED)
    
    # 1. Dados
    df = load_and_merge_data(PATH_GT, PATH_METADATA, BASE_IMG_DIR)
    IMAGE_TRANSFORMS, VAL_TRANSFORMS = setup_transforms()

    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(skf.split(df, df['target'], df['patient_id']))
    train_df, val_df = df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)

    # Loader Kwargs (Mantendo a otimização de Windows)
    loader_kwargs = {
        'batch_size': BATCH_SIZE, # Atenção: Agora é 16
        'num_workers': NUM_WORKERS,
        'pin_memory': True,
        'persistent_workers': PERSISTENT_WORKERS,
        'prefetch_factor': PREFETCH_FACTOR
    }

    train_loader = DataLoader(ISICDataset(train_df, IMAGE_TRANSFORMS), shuffle=True, **loader_kwargs)
    val_loader = DataLoader(ISICDataset(val_df, VAL_TRANSFORMS), shuffle=False, **loader_kwargs)

    # 2. Modelo (EfficientNetV2-S mantido, mas agora vendo inputs maiores)
    model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    model = model.to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_STAGE_1)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS_STAGE_1)
    
    print(f"\nIniciando Treino @ {IMG_SIZE}x{IMG_SIZE} com Batch {BATCH_SIZE}")
    
    # 3. Execução (MODIFICADA PARA RECEBER A LISTA E SALVAR O ARQUIVO)
    history_loss = train_model(model, train_loader, optimizer, torch.nn.CrossEntropyLoss(reduction='none'), GradScaler(), NUM_EPOCHS_STAGE_1, scheduler)
    
    # BLOCO ADICIONADO: SALVANDO O HISTÓRICO DE LOSS
    np.save("train_loss_history.npy", np.array(history_loss))
    print("[✓] Histórico de Loss do treinamento salvo com sucesso!")
    
    torch.save(model.state_dict(), "stage1_highres.pth")
    
    model = run_btm(model, train_df, K_HEADS, EPOCHS_HEAD, VAL_TRANSFORMS)
    
    # Validação com TTA
    evaluate_model_with_tta(model, val_loader)

if __name__ == '__main__':
    main()