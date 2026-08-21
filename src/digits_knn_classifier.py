# ==============================================================================
# EXPERIMENTO 02 - CLASSIFICADOR KNN PARA O CONJUNTO DIGITS
# ==============================================================================

# ------------------------------------------------------------------------------
# Importar bibliotecas
# ------------------------------------------------------------------------------

from sklearn.naive_bayes import GaussianNB, BernoulliNB
# import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import sys
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ------------------------------------------------------------------------------
# Ler o planilha Excel com os dados do conjunto DIGITS
# ------------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_DIR / 'data' / 'raw' / 'digits.xlsx'

dados = pd.read_excel(DATA_FILE)

dados = dados.iloc[:, 1:]

x = dados.iloc[:, :-1].values
y = dados.iloc[:, -1].values

# ------------------------------------------------------------------------------
#  Visualizar alguns digitos
# ------------------------------------------------------------------------------

plt.figure(figsize=(30, 180))
for i in range(0, 10):
    d_plot = plt.subplot(1, 10, i+1)
    d_plot.set_title("y = %.0f" % y[i])

    d_plot.imshow(x[i, :].reshape(8, 8),
                  # interpolation='spline16',
                  # interpolation='nearest',
                  interpolation='none',
                  cmap='binary',
                  vmin=0, vmax=16)
    # plt.text(-8, 3, "y = %.2f" % y[i])

    d_plot.set_xticks(())
    d_plot.set_yticks(())

plt.show()


# ------------------------------------------------------------------------------
# Embaralhar o conjunto de dados para garantir que a divisão entre os dados de
# treino e os dados de teste esteja isenta de qualquer viés de seleção
# ------------------------------------------------------------------------------

dados_embaralhados = dados.sample(frac=1, random_state=54319)

# ------------------------------------------------------------------------------
# Criar os arrays X e Y para o conjunto de treino e para o conjunto de teste
# ------------------------------------------------------------------------------

# conjunto de treino

x_treino = dados_embaralhados.iloc[:1297, :-1].values
y_treino = dados_embaralhados.iloc[:1297, -1].values

# conjunto de teste

x_teste = dados_embaralhados.iloc[1297:, :-1].values
y_teste = dados_embaralhados.iloc[1297:, -1].values

# -------------------------------------------------------------------------------
# Treinar um classificador KNN com o conjunto de treino
# -------------------------------------------------------------------------------

classificador = KNeighborsClassifier(n_neighbors=5, weights='uniform')

classificador = classificador.fit(x_treino, y_treino)

# -------------------------------------------------------------------------------
# Obter as respostas do classificador no mesmo conjunto onde foi treinado
# -------------------------------------------------------------------------------

y_resposta_treino = classificador.predict(x_treino)

# -------------------------------------------------------------------------------
# Obter as respostas do classificador no conjunto de teste
# -------------------------------------------------------------------------------

y_resposta_teste = classificador.predict(x_teste)

# -------------------------------------------------------------------------------
# Verificar a acurácia do classificador
# -------------------------------------------------------------------------------

print("\nCLASSIFICADOR KNN (DENTRO DA AMOSTRA)\n")

total = len(y_treino)
acertos = sum(y_resposta_treino == y_treino)
erros = sum(y_resposta_treino != y_treino)

print("Total de amostras: ", total)
print("Respostas corretas:", acertos)
print("Respostas erradas: ", erros)

acuracia = acertos / total

print("Acurácia = %.1f %%" % (100*acuracia))
print("Taxa Erro = %4.1f %%" % (100*(1-acuracia)))

print("\nCLASSIFICADOR KNN (FORA DA AMOSTRA)\n")

total = len(y_teste)
acertos = sum(y_resposta_teste == y_teste)
erros = sum(y_resposta_teste != y_teste)

print("Total de amostras: ", total)
print("Respostas corretas:", acertos)
print("Respostas erradas: ", erros)

acuracia = acertos / total

print("Acurácia  = %4.1f %%" % (100*acuracia))
print("Taxa Erro = %4.1f %%" % (100*(1-acuracia)))

sys.exit()

matriz_de_confusao = confusion_matrix(y_resposta_teste, y_teste)
print('Matriz de Confusao:\n\n', matriz_de_confusao)


# -------------------------------------------------------------------------------
# Verificar os erros cometidos pelo classificador
# -------------------------------------------------------------------------------

indice_erro = np.where(y_resposta_teste != y_teste)[0]

for i in range(len(indice_erro)):
    plt.figure(figsize=(30, 180))
    d_plot = plt.subplot(2, 10, 2*i+1)
    d_plot.set_title("gabarito = %d ; resposta = %d" %
                     (y_teste[indice_erro[i]], y_resposta_teste[indice_erro[i]]))

    d_plot.imshow(x_teste[indice_erro[i], :].reshape(8, 8),
                  # interpolation='spline16',
                  interpolation='nearest',
                  cmap='binary',
                  vmin=0, vmax=16)

    d_plot = plt.subplot(2, 10, 2*i+2)
    d_plot.set_title("gabarito = %d ; resposta = %d" %
                     (y_teste[indice_erro[i]], y_resposta_teste[indice_erro[i]]))

    d_plot.imshow(x_teste[indice_erro[i], :].reshape(8, 8),
                  interpolation='spline16',
                  # interpolation='nearest',
                  cmap='binary',
                  vmin=0, vmax=16)

    d_plot.set_xticks(())
    d_plot.set_yticks(())

plt.show()

# -------------------------------------------------------------------------------
# Verificar a variação da acurácia com o número de vizinhos
# -------------------------------------------------------------------------------
# import math


def get_weights(A):
    with np.errstate(divide='ignore'):
        B = 1 / np.sqrt(A)
    return B


print("\n  K TREINO  TESTE ERRTRN ERRTST")
print(  " -- ------ ------ ------ ------")

for k in range(1, 31):

    classificador = KNeighborsClassifier(n_neighbors=k, weights="distance")
    classificador = classificador.fit(x_treino, y_treino)

    y_resposta_treino = classificador.predict(x_treino)
    y_resposta_teste = classificador.predict(x_teste)

    acuracia_treino = sum(y_resposta_treino == y_treino)/len(y_treino)
    acuracia_teste = sum(y_resposta_teste == y_teste) / len(y_teste)

    # acuracia_treino = accuracy_score(y_resposta_treino,y_treino)
    # acuracia_teste  = accuracy_score(y_resposta_teste,y_teste)

    print(
        "%3d" % k,
        "%6.1f" % (100*acuracia_treino),
        "%6.1f" % (100*acuracia_teste),
        "%6.1f" % (100*(1-acuracia_treino)),
        "%6.1f" % (100*(1-acuracia_teste))
    )

# -------------------------------------------------------------------------------
# CLASSIFICADOR COM REGRESSÃO LOGÍSTICA
# -------------------------------------------------------------------------------

print(' ')
print("CLASSIFICADOR COM REGRESSÃO LOGÍSTICA:")
print(' ')


print("\n             C TREINO  TESTE")
print(" ------------- ------ ------")

# for c in [0.000001, 0.000010, 0.000100, 0.001, 0.010, 0.100, 1, 10, 100, 1000, 10000, 1000000]:
# for c in [0.001, 0.002, 0.005, 0.010, 0.020, 0.050, 0.100, 0.200, 0.500, 1.000]:

# for c in [.001, .002, .003, .004, .005, .006, .007, .008, .009, .010]:

for c in [.0050, .0052, .0054, .0056, .0058,
          .0060, .0062, .0064, .0066, .0068, .0070,
          ]:

    classificador = LogisticRegression(penalty='l2', C=c, max_iter=100000)
    classificador = classificador.fit(x_treino, y_treino)

    y_resposta_treino = classificador.predict(x_treino)
    y_resposta_teste = classificador.predict(x_teste)

    acuracia_treino = accuracy_score(y_resposta_treino, y_treino)
    acuracia_teste = accuracy_score(y_resposta_teste, y_teste)

    print(
        # "%3d"%k,
        "%14.6f" % c,
        "%6.1f" % (100*acuracia_treino),
        "%6.1f" % (100*acuracia_teste)
    )

sys.exit()

# -------------------------------------------------------------------------------
# CLASSIFICADOR BAYESIANO INGÊNUO
# -------------------------------------------------------------------------------

print(' ')
print("CLASSIFICADOR BAYESIANO INGÊNUO (BernoulliNB):")
print(' ')


classificador = BernoulliNB()
classificador = classificador.fit(x_treino, y_treino)
y_resposta_teste = classificador.predict(x_teste)
acuracia_teste = accuracy_score(y_resposta_teste, y_teste)

print("%6.1f" % (100*acuracia_teste))

print(' ')
print("CLASSIFICADOR BAYESIANO INGÊNUO (Multinomial):")
print(' ')


classificador = MultinomialNB()
classificador = classificador.fit(x_treino, y_treino)
y_resposta_teste = classificador.predict(x_teste)
acuracia_teste = accuracy_score(y_resposta_teste, y_teste)

print("%6.1f" % (100*acuracia_teste))

print(' ')
print("CLASSIFICADOR BAYESIANO INGÊNUO (GaussianNB):")
print(' ')


classificador = GaussianNB()
classificador = classificador.fit(x_treino, y_treino)
y_resposta_teste = classificador.predict(x_teste)
acuracia_teste = accuracy_score(y_resposta_teste, y_teste)

print("%6.1f" % (100*acuracia_teste))

sys.exit()

# -------------------------------------------------------------------------------
# CLASSIFICADOR LINEAR SVC
# -------------------------------------------------------------------------------

print(' ')
print("CLASSIFICADOR LINEAR SVC:")
print(' ')


print("\n           C  ACCTRE  ACCTES  ERRTRE  ERRTES")
print(" -----------  ------  ------  ------  ------")

for C in [
    0.000500,
    0.000600,
    0.000700,
    0.000800,
    0.000900,
    0.001000,
    0.001200,
    0.001400,
    0.001600,
    0.001800,
    0.002000,
]:

    classificador = LinearSVC(penalty='l2', C=C, max_iter=10000000, dual=True)
    classificador = classificador.fit(x_treino, y_treino)

    y_resposta_treino = classificador.predict(x_treino)
    y_resposta_teste = classificador.predict(x_teste)

    acuracia_treino = accuracy_score(y_resposta_treino, y_treino)
    acuracia_teste = accuracy_score(y_resposta_teste, y_teste)

    print(
        # "%3d"%k,
        "%11.6f" % C,
        "%8.1f" % (100*acuracia_treino),
        "%7.1f" % (100*acuracia_teste),
        "%7.1f" % (100 - 100*acuracia_treino),
        "%7.1f" % (100 - 100*acuracia_teste)
    )

# -------------------------------------------------------------------------------
# CLASSIFICADOR SVC COM KERNEL
# -------------------------------------------------------------------------------

print(' ')
print("CLASSIFICADOR SVC COM KERNEL:")
print(' ')


print("\n       C    GAMMA  TREINO  TESTE")
print(" -------  -------  ------  ------")

g = 1/64
for g in [0.0009, 0.0010, 0.0011, 0.0012, 0.0013, 0.0014]:
    for c in [0.5, 1, 2, 5, 10]:

        classificador = SVC(kernel='rbf', C=c, gamma=g, max_iter=1000000)
        classificador = classificador.fit(x_treino, y_treino)

        y_resposta_treino = classificador.predict(x_treino)
        y_resposta_teste = classificador.predict(x_teste)

        acuracia_treino = accuracy_score(y_resposta_treino, y_treino)
        acuracia_teste = accuracy_score(y_resposta_teste, y_teste)

        print(
            "%9.4f" % c,
            "%9.4f" % g,
            "%6.1f" % (100*acuracia_treino),
            "%6.1f" % (100*acuracia_teste)
        )

# -------------------------------------------------------------------------------
# AJUSTE FINO DO CLASSIFICADOR SVC COM KERNEL
# -------------------------------------------------------------------------------

print(' ')
print("AJUSTE FINO DO CLASSIFICADOR SVC COM KERNEL:")
print(' ')


print("\n       C    GAMMA  TREINO  TESTE")
print(" -------  -------  ------  ------")

# for c in [ 2.1, 2.2, 2.3, 2.4 ]:
#     for g in [0.00075,0.00077,0.00080,0.00082,0.00085,0.00087,0.00090]:

for c in [2]:
    for g in [0.0012]:

        classificador = SVC(kernel='rbf', C=c, gamma=g, max_iter=1000000)
        classificador = classificador.fit(x_treino, y_treino)

        y_resposta_treino = classificador.predict(x_treino)
        y_resposta_teste = classificador.predict(x_teste)

        acuracia_treino = accuracy_score(y_resposta_treino, y_treino)
        acuracia_teste = accuracy_score(y_resposta_teste, y_teste)

        print(
            "%7.1f" % c,
            "%7.5f" % g,
            "%6.1f" % (100*acuracia_treino),
            "%6.1f" % (100*acuracia_teste)
        )


# for g in [0.0009, 0.0010, 0.0011, 0.0012, 0.0013]:
#     for c in [1, 1.5, 2, 2.5, 3]:

# -------------------------------------------------------------------------------
# CLASSIFICADOR COM ÁRVORE DE DECISÃO
# -------------------------------------------------------------------------------

print(' ')
print("CLASSIFICADOR COM ÁRVORE DE DECISÃO:")
print(' ')


classificador = DecisionTreeClassifier(
    criterion='gini',   # 'gini', 'entropy' ou 'logloss'
    max_depth=16,
    random_state=0
)

classificador = classificador.fit(x_treino, y_treino)

y_resposta = classificador.predict(x_teste)

total = len(y_teste)
acertos = sum(y_resposta == y_teste)
erros = sum(y_resposta != y_teste)

print("Total de amostras: ", total)
print("Respostas corretas:", acertos)
print("Respostas erradas: ", erros)

acuracia = acertos / total

print("Acurácia: %6.1f" % (100*acuracia))

# -------------------------------------------------------------------------------
# VARIANDO A PROFUNDIDADE DA ÁRVORE DE DECISÃO
# -------------------------------------------------------------------------------

print(' ')
print("VARIANDO A PROFUNDIDADE DA ÁRVORE DE DECISÃO:")
print(' ')

print("\n  D TREINO  TESTE")
print(" -- ------ ------")

for d in range(2, 21):

    classificador = DecisionTreeClassifier(
        criterion='gini',   # 'gini', 'entropy' ou 'log_loss'
        max_depth=d,
        random_state=0
    )

    classificador = classificador.fit(x_treino, y_treino)

    y_resposta_treino = classificador.predict(x_treino)
    y_resposta_teste = classificador.predict(x_teste)

    acuracia_treino = sum(y_resposta_treino == y_treino)/len(y_treino)
    acuracia_teste = sum(y_resposta_teste == y_teste) / len(y_teste)

    # acuracia_treino = accuracy_score(y_resposta_treino,y_treino)
    # acuracia_teste  = accuracy_score(y_resposta_teste,y_teste)

    print(
        "%3d" % d,
        "%6.1f" % (100*acuracia_treino),
        "%6.1f" % (100*acuracia_teste)
    )

sys.exit()


# -------------------------------------------------------------------------------
# CLASSIFICADOR RANDOM FOREST
# -------------------------------------------------------------------------------

print(' ')
print("CLASSIFICADOR COM RANDOM FOREST:")
print(' ')


print("\n  N TREINO  TESTE   ERRO")
print(" -- ------ ------ ------")

for k in range(5, 201, 5):

    classificador = RandomForestClassifier(
        n_estimators=k,
        max_features='sqrt',
        oob_score=True,
        max_depth=10,
        random_state=123
    )

    classificador = classificador.fit(x_treino, y_treino)

    y_resposta_treino = classificador.predict(x_treino)
    y_resposta_teste = classificador.predict(x_teste)

    acuracia_treino = sum(y_resposta_treino == y_treino)/len(y_treino)
    acuracia_teste = sum(y_resposta_teste == y_teste) / len(y_teste)

    # acuracia_treino = accuracy_score(y_resposta_treino,y_treino)
    # acuracia_teste  = accuracy_score(y_resposta_teste,y_teste)

    print(
        "%3d" % k,
        "%6.1f" % (100*acuracia_treino),
        "%6.1f" % (100*acuracia_teste),
        "%6.1f" % (100*(1-acuracia_teste)),
        "%6.1f" % (100*classificador.oob_score_)
    )


print(' ')
print("RANDOM FOREST COM FILTRO DE FEATURE IMPORTANCE:")
print(' ')

x_treino_reduzido = x_treino[:, classificador.feature_importances_ > 0.01]
x_teste_reduzido = x_teste[:, classificador.feature_importances_ > 0.01]

print("\n  N TREINO  TESTE   ERRO")
print(" -- ------ ------ ------")

for k in range(5, 201, 5):

    classificador = RandomForestClassifier(
        n_estimators=k,
        max_features=8,
        oob_score=False,
        max_depth=10,
        random_state=123
    )

    classificador = classificador.fit(x_treino_reduzido, y_treino)

    y_resposta_treino = classificador.predict(x_treino_reduzido)
    y_resposta_teste = classificador.predict(x_teste_reduzido)

    acuracia_treino = sum(y_resposta_treino == y_treino)/len(y_treino)
    acuracia_teste = sum(y_resposta_teste == y_teste) / len(y_teste)

    # acuracia_treino = accuracy_score(y_resposta_treino,y_treino)
    # acuracia_teste  = accuracy_score(y_resposta_teste,y_teste)

    print(
        "%3d" % k,
        "%6.1f" % (100*acuracia_treino),
        "%6.1f" % (100*acuracia_teste),
        "%6.1f" % (100*(1-acuracia_teste))
    )


# -------------------------------------------------------------------------------
# CLASSIFICADOR COM REDE NEURAL
# -------------------------------------------------------------------------------


# OS LABELS DEVEM SER BOOLEANOS, UM PARA CADA CLASSE

z_treino = np.zeros((y_treino.shape[0], 10))
for i in range(y_treino.shape[0]):
    z_treino[i, y_treino[i]] = 1

z_teste = np.zeros((y_teste.shape[0], 10))
for i in range(y_teste.shape[0]):
    z_teste[i, y_teste[i]] = 1


print(" ")
print(" REDE NEURAL USANDO TENSORFLOW")
print(" ")
print(" NEURON  TREINO  TESTE")
print(" ------ ------ ------")

for n in range(100, 101, 1):

    classificador = tf.keras.models.Sequential()

    # CAMADA DE ENTRADA COM 64 NEURONIOS (1 PARA CADA ATRIBUTO)

    classificador.add(tf.keras.layers.Flatten(input_shape=(64,)))

    # CAMADAS INTERNAS OCULTAS (PROJETO LIVRE)

    classificador.add(tf.keras.layers.Dense(100, tf.nn.sigmoid))
    classificador.add(tf.keras.layers.Dense(100, tf.nn.sigmoid))

    # CAMADA DE SAIDA COM 10 NEURONIOS (1 PARA CADA CLASSE)

    classificador.add(tf.keras.layers.Dense(10, tf.nn.sigmoid))

    classificador.compile(
        optimizer="adam",  # opcoes disponiveis: SGD RMSprop Adam Adadelta Adagrad Adamax Nadam Ftrl
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )  # vejam https://keras.io/api/models/model_training_apis/

    classificador.fit(
        x_treino,
        z_treino,
        validation_data=(x_teste, z_teste),
        batch_size=32,
        epochs=100,
        verbose=1
    )

    z_resposta_treino = classificador.predict(x_treino)
    y_resposta_treino = np.argmax(z_resposta_treino, axis=1)

    z_resposta_teste = classificador.predict(x_teste)
    y_resposta_teste = np.argmax(z_resposta_teste, axis=1)

    acuracia_treino = accuracy_score(y_resposta_treino, y_treino)
    acuracia_teste = accuracy_score(y_resposta_teste, y_teste)

    print(
        "%6d" % n,
        "%6.1f" % (100*acuracia_treino),
        "%6.1f" % (100*acuracia_teste)
    )
