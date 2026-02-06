import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import KFold

# Import locali
from src.utils import load_data
from src.neural_net import NeuralNetwork

# --- CONFIGURAZIONE ---
DATA_PATH = 'data/secondary_data.csv'
EPOCHS_CV = 400       # Epoche per la Cross Validation
EPOCHS_FINAL = 1000   # Epoche per il training finale
K_FOLDS = 3           # Numero di Fold

# --- GRIGLIA IPERPARAMETRI ---
PARAM_GRID = {
    'learning_rate': [0.1, 0.05],
    'hidden_layers': [[64, 32], [32, 16]]
}

def train_and_evaluate(X_tr, y_tr, X_val, y_val, params, epochs, description="Training", leave_bar=False):
    """
    Funzione per addestrare la rete. Restituisce:
    - accuratezza finale
    - il modello addestrato
    - lista della loss per ogni epoca
    - lista dell'accuratezza (training) per ogni epoca
    """
    n_features = X_tr.shape[0]
    
    # Architettura
    layers_dims = [n_features] + params['hidden_layers'] + [1]
    
    # Inizializzazione Rete
    nn = NeuralNetwork(layers_dims, learning_rate=params['learning_rate'])
    
    costs = []
    accuracies = []

    # Barra di caricamento
    iterator = tqdm(range(epochs), desc=description, leave=leave_bar, colour='green', ncols=100)
        
    for i in iterator:
        # Forward
        AL, caches = nn.forward_propagation(X_tr)
        # Costo
        cost = nn.compute_loss(AL, y_tr)
        # Backward
        grads = nn.backward_propagation(AL, y_tr, caches)
        # Update
        nn.update_parameters(grads)
        
        # Salvataggio metriche per i grafici
        predictions = (AL > 0.5).astype(int)
        acc_train = np.mean(predictions == y_tr)
        
        costs.append(cost)
        accuracies.append(acc_train)
        
        # Aggiorna la barra ogni 10 epoche
        if i % 10 == 0:
            iterator.set_postfix({'Loss': f'{cost:.4f}', 'Acc': f'{acc_train:.2%}'})
    
    # Valutazione finale sul validation set fornito
    y_pred_val = nn.predict(X_val)
    acc_val = accuracy_score(y_val.flatten(), y_pred_val.flatten())
    
    return acc_val, nn, costs, accuracies

def main():
    print("--- PROGETTO MOBD: ---")
    
    # 1. Caricamento Dati
    print("Caricamento dati...")
    X, X_test_final, y, y_test_final = load_data(DATA_PATH)
    
    X_for_kfold = X.T 
    y_for_kfold = y.T
    
    print(f"Dataset Training Totale: {X.shape[1]} campioni")
    
    # --- FASE 1: GRID SEARCH CON CROSS VALIDATION ---
    print(f"\n[FASE 1] Inizio Cross Validation (K={K_FOLDS})...")
    
    best_avg_acc = 0
    best_params = {}

    for lr in PARAM_GRID['learning_rate']:
        for layers in PARAM_GRID['hidden_layers']:
            
            current_params = {'learning_rate': lr, 'hidden_layers': layers}
            print(f"\n> Testing: LR={lr}, Arch={layers}")
            
            kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
            fold_accuracies = []
            
            for fold, (train_idx, val_idx) in enumerate(kf.split(X_for_kfold)):
                X_fold_train = X_for_kfold[train_idx].T
                y_fold_train = y_for_kfold[train_idx].T
                X_fold_val = X_for_kfold[val_idx].T
                y_fold_val = y_for_kfold[val_idx].T
                
                acc, _, _, _ = train_and_evaluate(
                    X_fold_train, y_fold_train, 
                    X_fold_val, y_fold_val, 
                    current_params, EPOCHS_CV, 
                    description=f"Fold {fold+1}/{K_FOLDS}", 
                    leave_bar=False 
                )
                
                fold_accuracies.append(acc)
            
            avg_acc = np.mean(fold_accuracies)
            print(f"  => MEDIA ACCURACY: {avg_acc*100:.2f}%")
            
            if avg_acc > best_avg_acc:
                best_avg_acc = avg_acc
                best_params = current_params

    print(f"\n" + "="*40)
    print(f" VINCITORE: LR={best_params['learning_rate']}, Layers={best_params['hidden_layers']}")
    print(f"="*40)

    # --- FASE 2: ADDESTRAMENTO FINALE ---
    print(f"\n[FASE 2] Addestramento Modello Finale (Full Training Set)...")
    
    # Qui recuperiamo le liste 'final_costs' e 'final_accuracies' per i grafici
    acc_final, best_model, final_costs, final_accuracies = train_and_evaluate(
        X, y, X, y,
        best_params, EPOCHS_FINAL, 
        description="Training Finale", 
        leave_bar=True
    )
    
    # --- NUOVO: GRAFICI ANDAMENTO TRAIN ---
    sns.set_style("whitegrid")
    plt.figure(figsize=(14, 5))

    # Grafico 1: Loss
    plt.subplot(1, 2, 1)
    plt.plot(final_costs, label='Rischio Empirico (Loss)', color='blue')
    plt.xlabel('Epoche')
    plt.ylabel('Costo (Cross-Entropy)')
    plt.title('Convergenza della Loss durante il Training')
    plt.legend()

    # Grafico 2: Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(final_accuracies, label='Training Accuracy', color='orange')
    plt.xlabel('Epoche')
    plt.ylabel('Accuratezza')
    plt.title('Miglioramento dell\'Accuratezza')
    plt.legend()

    plt.tight_layout()
    plt.show()
    
    # --- FASE 3: VALUTAZIONE COMPLETA ---
    print("\n\n[FASE 3] Report Finale sul Test Set (Dati mai visti)...")
    
    y_pred_test = best_model.predict(X_test_final)
    y_true_flat = y_test_final.flatten()
    y_pred_flat = y_pred_test.flatten()
    
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_true_flat, y_pred_flat, 
                                target_names=['Commestibile (0)', 'Velenoso (1)'], 
                                digits=4))

    print("Generazione Matrice di Confusione...")
    cm = confusion_matrix(y_true_flat, y_pred_flat)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Commestibile', 'Velenoso'], 
                yticklabels=['Commestibile', 'Velenoso'])
    
    plt.title(f'Confusion Matrix\nBest Params: LR={best_params["learning_rate"]}, Layers={best_params["hidden_layers"]}')
    plt.ylabel('Reale')
    plt.xlabel('Predetto')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()