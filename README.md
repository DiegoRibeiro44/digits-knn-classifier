# Digits KNN Classifier

Experimento de classificação de dígitos manuscritos (imagens 8×8) com **k-NN** e comparação com outros classificadores, incluindo inspeção visual das amostras e avaliação dentro e fora da amostra.

## Problema resolvido

Classificar corretamente imagens 8×8 de dígitos e comparar o efeito de diferentes hiperparâmetros (`k`, `C`, `gamma`, profundidade e número de árvores).

## Abordagem

- leitura da base em Excel;
- embaralhamento e divisão manual entre treino (1297) e teste (500);
- treinamento com `KNeighborsClassifier`, matriz de confusão e visualização dos erros;
- variação de `k` de 1 a 30;
- experimentos com regressão logística, Naive Bayes, SVC linear, SVC com kernel RBF, árvore de decisão, Random Forest e rede neural densa (TensorFlow/Keras).

## Stack

- Python 3.10+
- pandas, numpy, matplotlib, scikit-learn, openpyxl
- TensorFlow / Keras (exige uma versão do Python suportada pelo TensorFlow)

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

O script exibe (via `plt.show()`) algumas amostras e os dígitos classificados incorretamente; feche as janelas para a execução continuar. No terminal, imprime acertos, erros e acurácia do k-NN, a matriz de confusão (linhas = classe real, colunas = classe prevista) e uma tabela de acurácia por hiperparâmetro para cada modelo. A execução completa levou cerca de 1 min 30 s em CPU.

Acurácia no conjunto de teste:

| Modelo | Acurácia |
|--------|---------:|
| k-NN (`k=5`, pesos uniformes) | 98,6 % |
| Regressão logística (`C` de 0,005 a 0,007) | 97,4 % a 98,2 % |
| Naive Bayes (Bernoulli / Multinomial / Gaussian) | 86,6 % / 90,2 % / 84,8 % |
| SVC linear | 97,0 % a 97,2 % |
| SVC com kernel RBF (`C=2`, `gamma=0,0012`) | 99,4 % |
| Árvore de decisão (`max_depth=16`) | 85,4 % |
| Random Forest (200 árvores) | 97,8 % |
| Rede neural densa | cerca de 98 % (varia a cada execução, sem semente fixa) |

## Limitações

- Os hiperparâmetros são comparados diretamente no conjunto de teste, sem validação cruzada nem conjunto de validação; os melhores valores tendem a ser otimistas. Com 500 amostras, 0,2 ponto percentual corresponde a uma única imagem.
- Na variação de `k`, os pesos são por distância (`weights="distance"`): cada amostra de treino é vizinha de si mesma, e por isso a acurácia de treino é sempre 100 %.
- Nas linhas do Random Forest com poucas árvores, a coluna OOB não é confiável (o scikit-learn emite um aviso).

## Licença

Código sob a [licença MIT](LICENSE). Dados, enunciados e outros materiais de terceiros seguem os termos de origem.
