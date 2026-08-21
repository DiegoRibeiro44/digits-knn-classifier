# Digits KNN Classifier

Experimento de classificação de dígitos manuscritos (imagens 8×8) com **k-NN**, incluindo inspeção visual das amostras e avaliação dentro e fora da amostra.

## Problema resolvido

Classificar corretamente imagens 8×8 de dígitos e comparar o efeito de diferentes hiperparâmetros (`k`).

## Abordagem

- leitura da base em Excel;
- embaralhamento e divisão manual entre treino e teste;
- treinamento com `KNeighborsClassifier`;
- comparação de acurácia e experimentos com regressão logística.

## Stack

- Python 3.10+
- pandas, numpy, matplotlib, scikit-learn

## Estrutura

```text
digits-knn-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── raw/
│       └── digits.xlsx      # base incluída (versionada)
├── outputs/
└── src/
    └── digits_knn_classifier.py
```

## Dados

A base (`data/raw/digits.xlsx`) acompanha o projeto e é versionada — não é preciso baixar nada. O caminho é resolvido de forma relativa via `Path(__file__)`, então roda de qualquer diretório.

## Como executar

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
python src/digits_knn_classifier.py
```

## Resultado esperado

O script imprime total de amostras, acertos, erros e acurácia percentual, e exibe (via `plt.show()`) as amostras e as curvas comparativas por valor de `k`.
