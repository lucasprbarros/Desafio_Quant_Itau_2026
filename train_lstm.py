import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, accuracy_score, f1_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ============================================================
# CONFIGURAÇÃO DE SEMENTES E DISPOSITIVO
# ============================================================
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo selecionado: {device}")

# ============================================================
# DATASET PYTORCH
# ============================================================
class StockDataset(Dataset):
    def __init__(self, X_path, y_path):
        # Carrega as matrizes do numpy
        self.X = np.load(X_path)
        y_raw = np.load(y_path)
        
        # Mapeia os rótulos originais de B3 ([-1, 0, 1]) para índices PyTorch ([0, 1, 2])
        # -1.0 -> 0 (Queda)
        #  0.0 -> 1 (Estabilidade)
        #  1.0 -> 2 (Alta)
        self.y = (y_raw + 1).astype(np.int64)
        
        # Converte para tensores PyTorch
        self.X_tensor = torch.tensor(self.X, dtype=torch.float32)
        self.y_tensor = torch.tensor(self.y, dtype=torch.long)
        
    def __len__(self):
        return len(self.y)
        
    def __getitem__(self, idx):
        return self.X_tensor[idx], self.y_tensor[idx]

# ============================================================
# ARQUITETURA DO MODELO LSTM
# ============================================================
class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim=3, dropout=0.4):
        super(LSTMClassifier, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Camada LSTM
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Layer Normalization e Dropout de regularização
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Camada Linear totalmente conectada
        self.fc = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_dim)
        lstm_out, (hn, cn) = self.lstm(x)
        
        # Global Average Pooling ao longo do eixo temporal (sequence_length = dim 1)
        pooled_out = torch.mean(lstm_out, dim=1)
        
        # Regularização
        out = self.layer_norm(pooled_out)
        out = self.dropout(out)
        
        # Logits das 3 classes
        logits = self.fc(out)
        return logits

# ============================================================
# FUNÇÃO PRINCIPAL DE EXECUÇÃO
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Treinamento do modelo LSTM para direção de ações B3")
    parser.add_argument("--data_dir", type=str, default="processed_data", help="Diretório dos dados processados")
    parser.add_argument("--epochs", type=int, default=50, help="Número máximo de épocas")
    parser.add_argument("--batch_size", type=int, default=64, help="Tamanho do batch")
    parser.add_argument("--lr", type=float, default=0.001, help="Taxa de aprendizado")
    parser.add_argument("--hidden_dim", type=int, default=32, help="Dimensão oculta da LSTM")
    parser.add_argument("--num_layers", type=int, default=2, help="Número de camadas da LSTM")
    parser.add_argument("--dropout", type=float, default=0.4, help="Taxa de dropout")
    parser.add_argument("--patience", type=int, default=15, help="Paciência para Early Stopping")
    args = parser.parse_args()

    # 1. Carregamento dos Datasets
    print("\n--- Carregando datasets... ---")
    train_dataset = StockDataset(
        os.path.join(args.data_dir, "X_train.npy"),
        os.path.join(args.data_dir, "y_train.npy")
    )
    val_dataset = StockDataset(
        os.path.join(args.data_dir, "X_val.npy"),
        os.path.join(args.data_dir, "y_val.npy")
    )
    test_dataset = StockDataset(
        os.path.join(args.data_dir, "X_test.npy"),
        os.path.join(args.data_dir, "y_test.npy")
    )
    
    # Criando Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Amostras de Treino:   {len(train_dataset)}")
    print(f"Amostras de Validação:{len(val_dataset)}")
    print(f"Amostras de Teste:    {len(test_dataset)}")

    # 2. Inicializando Modelo, Otimizador e Critério
    input_dim = train_dataset.X.shape[-1] # Agora será 18 após redução de dimensionalidade
    model = LSTMClassifier(
        input_dim=input_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        output_dim=3,
        dropout=args.dropout
    ).to(device)
    
    # Calcula pesos das classes para a perda (tratar leve desbalanceamento)
    y_train_arr = train_dataset.y
    class_counts = np.bincount(y_train_arr, minlength=3)
    total_samples = len(y_train_arr)
    # pesos inversamente proporcionais às frequências
    class_weights = total_samples / (3.0 * class_counts)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Pesos de classe calculados para a perda: Queda={class_weights[0]:.2f}, Estabilidade={class_weights[1]:.2f}, Alta={class_weights[2]:.2f}")
    
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # 3. Loop de Treinamento
    print("\n--- Iniciando Treinamento... ---")
    train_losses = []
    val_losses = []
    
    best_val_loss = float("inf")
    epochs_no_improve = 0
    model_save_path = os.path.join(args.data_dir, "best_lstm_model.pth")
    
    for epoch in range(1, args.epochs + 1):
        # Modo Treino
        model.train()
        running_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            
            # Backward pass e otimização
            loss.backward()
            optimizer.step()
            
            running_train_loss += loss.item() * X_batch.size(0)
            
        epoch_train_loss = running_train_loss / len(train_dataset)
        train_losses.append(epoch_train_loss)
        
        # Modo Avaliação (Validação)
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                running_val_loss += loss.item() * X_batch.size(0)
                
        epoch_val_loss = running_val_loss / len(val_dataset)
        val_losses.append(epoch_val_loss)
        
        print(f"Época {epoch:02d}/{args.epochs:02d} | Perda Treino: {epoch_train_loss:.4f} | Perda Val: {epoch_val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Atualizar Scheduler
        scheduler.step(epoch_val_loss)
        
        # Early Stopping
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
            # Salva os pesos do melhor modelo
            torch.save(model.state_dict(), model_save_path)
            print("  -> Modelo salvo como melhor época (perda de validação reduziu)")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"  -> Early stopping disparado após {epochs_no_improve} épocas sem melhora.")
                break

    # 4. Plot da Curva de Perda
    os.makedirs("analysis_graphs", exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Perda de Treinamento")
    plt.plot(val_losses, label="Perda de Validação")
    plt.title("Curva de Perda do Modelo LSTM")
    plt.xlabel("Épocas")
    plt.ylabel("Perda (CrossEntropyLoss)")
    plt.legend()
    plt.grid(True)
    loss_curve_path = "analysis_graphs/lstm_loss_curve.png"
    plt.savefig(loss_curve_path)
    plt.close()
    print(f"\nCurva de perda salva em: {loss_curve_path}")

    # 5. Avaliação do Melhor Modelo no Conjunto de Teste (2026)
    print("\n--- Avaliando no Conjunto de Teste (2026) ---")
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path, map_location=device))
        print("Carregado o melhor modelo salvo durante o treinamento.")
    
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y_batch.numpy())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    # Mapeia de volta para os rótulos da B3 ([-1, 0, 1]) para exibição
    targets_b3 = all_targets - 1
    preds_b3 = all_preds - 1
    
    # Métricas
    accuracy = accuracy_score(targets_b3, preds_b3)
    f1 = f1_score(targets_b3, preds_b3, average="weighted")
    print(f"\nAcurácia no Teste: {accuracy:.4f}")
    print(f"F1-Score (Weighted) no Teste: {f1:.4f}")
    
    print("\nRelatório de Classificação Completo:")
    target_names = ["Queda (-1)", "Estabilidade (0)", "Alta (1)"]
    # Garante que as classes impressas reflitam apenas as presentes nas predições ou alvos
    unique_classes = np.unique(np.concatenate([targets_b3, preds_b3]))
    unique_names = [target_names[int(c + 1)] for c in unique_classes]
    
    print(classification_report(targets_b3, preds_b3, labels=unique_classes, target_names=unique_names))

if __name__ == "__main__":
    main()
