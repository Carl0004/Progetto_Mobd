# Classificazione Funghi - Rete Neurale da Zero

Progetto per il corso di Metodi di Ottimizzazione per Big Data.
Implementazione di una Rete Neurale Feedforward (MLP) realizzata interamente con **NumPy**, per la classificazione binaria di funghi.

## Caratteristiche
*   **From Scratch:** Implementazione manuale di Forward propagation, Cross-Entropy Loss, Backpropagation e Gradient Descent.
*   **Model Selection:** K-Fold Cross-Validation per la scelta degli iperparametri.
*   **Metriche:** Calcolo di Accuracy, Precision, Recall e Matrice di Confusione.

## Struttura
```text
Progetto/
├── data/
│   └── secondary_data.csv  # Dataset
├── src/
│   ├── neural_net.py       # Logica della rete
│   ├── activations.py      # Funzioni di attivazione (Sigmoid, ReLU)
│   └── utils.py            # Caricamento e preprocessing
├── main.py                 # Script di training e test
└── requirements.txt        # Dipendenze
```

## Installazione e Utilizzo

1.  Clonare il repository e installare le dipendenze:
    ```bash
    pip install -r requirements.txt
    ```
2.  Assicurarsi che `secondary_data.csv` sia nella cartella `data/`.
3.  Avviare il training:
    ```bash
    python main.py
    ```

## Risultati
Il modello finale ha raggiunto un'accuratezza del **99.75%** sul Test Set.

**Autore:** Carlo De Carolis
