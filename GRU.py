import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# CONFIGURAÇÕES
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE_TRAIN = 64
BATCH_SIZE_EVAL = 128

EPOCHS = 100
LEARNING_RATE = 1e-3
PATIENCE = 15
WEIGHT_DECAY = 1e-4

# A11: problema de 3 classes -- o rótulo 0 (barreira de tempo) agora tem
# significado real (ver labeling.py get_bins), então ele entra como uma
# classe própria em vez de ser descartado por padrão. Mapeamento:
#   -1 (queda) -> 0, 0 (neutro/tempo) -> 1, 1 (alta) -> 2
NUM_CLASSES = 3
LABEL_MAP = {-1: 0, 0: 1, 1: 2}

print("Dispositivo utilizado:", DEVICE)


# ============================================================
# DATASET
# ============================================================

class FinancialDataset(Dataset):

    def __init__(self, X, y):

        self.X = torch.as_tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.as_tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):

        return len(self.y)

    def __getitem__(self, idx):

        return (
            self.X[idx],
            self.y[idx]
        )


# ============================================================
# MODELO GRU
# ============================================================

class FinancialGRU(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        num_layers=2,
        num_classes=2,
        dropout=0.3
    ):

        super().__init__()

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.norm = nn.LayerNorm(
            hidden_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.fc = nn.Linear(
            hidden_dim,
            num_classes
        )


    def forward(self, x):

        _, h_n = self.gru(x)

        last_hidden = h_n[-1]

        out = self.norm(
            last_hidden
        )

        out = self.dropout(
            out
        )

        return self.fc(out)


# ============================================================
# AVALIAÇÃO
# ============================================================

def evaluate(
    model,
    loader,
    criterion=None
):

    model.eval()

    total_loss = 0.0

    all_preds = []
    all_targets = []

    with torch.no_grad():

        for xb, yb in loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            logits = model(xb)

            if criterion is not None:

                loss = criterion(
                    logits,
                    yb
                )

                total_loss += (
                    loss.item()
                    *
                    xb.size(0)
                )

            preds = logits.argmax(
                dim=1
            )

            all_preds.append(
                preds.cpu().numpy()
            )

            all_targets.append(
                yb.cpu().numpy()
            )


    y_pred = np.concatenate(
        all_preds
    )

    y_true = np.concatenate(
        all_targets
    )


    if criterion is not None:

        avg_loss = (
            total_loss
            /
            len(loader.dataset)
        )

    else:

        avg_loss = None


    f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )


    return (
        avg_loss,
        f1,
        y_true,
        y_pred
    )


# ============================================================
# TREINAMENTO
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    class_weights
):

    model.to(DEVICE)


    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )


    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )


    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5
    )


    best_f1 = -1.0

    best_state = None

    wait = 0


    for epoch in range(
        1,
        EPOCHS + 1
    ):


        model.train()

        train_loss = 0.0


        for xb, yb in train_loader:

            xb = xb.to(DEVICE)

            yb = yb.to(DEVICE)


            optimizer.zero_grad()


            logits = model(
                xb
            )


            loss = criterion(
                logits,
                yb
            )


            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )


            optimizer.step()


            train_loss += (
                loss.item()
                *
                xb.size(0)
            )


        train_loss /= len(
            train_loader.dataset
        )


        val_loss, val_f1, _, _ = evaluate(
            model,
            val_loader,
            criterion
        )


        scheduler.step(
            val_f1
        )


        current_lr = (
            optimizer.param_groups[0]["lr"]
        )


        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_f1={val_f1:.4f} | "
            f"lr={current_lr:.6f}"
        )


        if val_f1 > best_f1:

            best_f1 = val_f1

            wait = 0


            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }


        else:

            wait += 1


            if wait >= PATIENCE:

                print(
                    f"\nEarly stopping na epoch {epoch}."
                )

                print(
                    f"Melhor F1 de validação: "
                    f"{best_f1:.4f}"
                )

                break


    model.load_state_dict(
        best_state
    )


    return model


# ============================================================
# AVALIAÇÃO FINAL NO TESTE
# ============================================================

def evaluate_test(
    model,
    test_loader
):

    model.eval()


    all_probs = []

    all_preds = []

    all_targets = []


    with torch.no_grad():

        for xb, yb in test_loader:

            xb = xb.to(DEVICE)


            logits = model(
                xb
            )


            probs = torch.softmax(
                logits,
                dim=1
            )


            preds = probs.argmax(
                dim=1
            )


            all_probs.append(
                probs.cpu().numpy()
            )


            all_preds.append(
                preds.cpu().numpy()
            )


            all_targets.append(
                yb.numpy()
            )


    y_prob = np.concatenate(
        all_probs
    )


    y_pred = np.concatenate(
        all_preds
    )


    y_true = np.concatenate(
        all_targets
    )


    cm = confusion_matrix(
        y_true,
        y_pred
    )


    print(
        "\nMatriz de confusão:"
    )

    print(
        cm
    )


    metrics = {

        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "auc_roc": roc_auc_score(
            y_true,
            y_prob,
            multi_class="ovr",
            average="macro"
        ) if y_prob.shape[1] > 2 else roc_auc_score(
            y_true,
            y_prob[:, 1]
        )
    }


    print(
        "\n===================================="
    )

    print(
        "MÉTRICAS NO TESTE"
    )

    print(
        "===================================="
    )


    for name, value in metrics.items():

        print(
            f"{name}: {value:.4f}"
        )


    return metrics


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

if __name__ == "__main__":


    # --------------------------------------------------------
    # 1. CARREGAR OS DADOS
    # --------------------------------------------------------

    X_train = np.load(
        "processed_data/X_train.npy"
    )

    y_train = np.load(
        "processed_data/y_train.npy"
    )

    X_val = np.load(
        "processed_data/X_val.npy"
    )

    y_val = np.load(
        "processed_data/y_val.npy"
    )

    X_test = np.load(
        "processed_data/X_test.npy"
    )


    y_test = np.load(
        "processed_data/y_test.npy"
    )


    print(
        "\nDados carregados:"
    )


    print(
        "X_train:",
        X_train.shape
    )


    print(
        "y_train:",
        y_train.shape
    )


    print(
        "X_val:",
        X_val.shape
    )


    print(
        "y_val:",
        y_val.shape
    )


    print(
        "X_test:",
        X_test.shape
    )


    print(
        "y_test:",
        y_test.shape
    )


    print(
        "\nDistribuição original do treino:"
    )


    print(
        np.unique(
            y_train,
            return_counts=True
        )
    )


    print(
        "\nDistribuição original da validação:"
    )


    print(
        np.unique(
            y_val,
            return_counts=True
        )
    )


    print(
        "\nDistribuição original do teste:"
    )


    print(
        np.unique(
            y_test,
            return_counts=True
        )
    )


    # --------------------------------------------------------
    # 2. REMAPEAR PARA 3 CLASSES (A11)
    #
    # A classe neutra (0) NÃO é mais descartada -- ela agora representa um
    # evento resolvido pela barreira de tempo (ver labeling.py get_bins), um
    # rótulo com significado real, não sign(ret)==0. Mapeamento de rótulo
    # original -> índice de classe do modelo:
    #   -1 (queda) -> 0
    #    0 (neutro/tempo) -> 1
    #   +1 (alta) -> 2
    # --------------------------------------------------------

    y_train = np.vectorize(LABEL_MAP.get)(y_train).astype(np.int64)
    y_val = np.vectorize(LABEL_MAP.get)(y_val).astype(np.int64)
    y_test = np.vectorize(LABEL_MAP.get)(y_test).astype(np.int64)

    print(
        "\nClasses após remapeamento (0=queda, 1=neutro, 2=alta):"
    )


    print(
        np.unique(
            y_train,
            return_counts=True
        )
    )


    print(
        np.unique(
            y_val,
            return_counts=True
        )
    )


    print(
        np.unique(
            y_test,
            return_counts=True
        )
    )


    # --------------------------------------------------------
    # 3. DISTRIBUIÇÃO DAS CLASSES
    # --------------------------------------------------------

    class_counts = np.bincount(
        y_train,
        minlength=NUM_CLASSES
    )


    print(
        "\nQuantidade por classe:"
    )


    print(
        class_counts
    )


    class_weights = (
        len(y_train)
        /
        (
            NUM_CLASSES
            *
            class_counts
        )
    )


    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=DEVICE
    )


    print(
        "Pesos das classes:"
    )


    print(
        class_weights.cpu().numpy()
    )


    # --------------------------------------------------------
    # 5. DATASETS
    # --------------------------------------------------------

    train_dataset = FinancialDataset(
        X_train,
        y_train
    )


    val_dataset = FinancialDataset(
        X_val,
        y_val
    )


    test_dataset = FinancialDataset(
        X_test,
        y_test
    )


    # --------------------------------------------------------
    # 6. DATALOADERS
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE_TRAIN,
        shuffle=True
    )


    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE_EVAL,
        shuffle=False
    )


    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE_EVAL,
        shuffle=False
    )


    # --------------------------------------------------------
    # 7. CRIAR MODELO
    # --------------------------------------------------------

    model = FinancialGRU(
        input_dim=X_train.shape[2],
        hidden_dim=64,
        num_layers=2,
        num_classes=NUM_CLASSES,
        dropout=0.3
    )


    print(
        "\nModelo criado."
    )


    print(
        "Número de features:",
        X_train.shape[2]
    )


    # --------------------------------------------------------
    # 8. TREINAR
    # --------------------------------------------------------

    model = train_model(
        model,
        train_loader,
        val_loader,
        class_weights
    )


    # --------------------------------------------------------
    # 9. TESTAR
    # --------------------------------------------------------

    evaluate_test(
        model,
        test_loader
    )