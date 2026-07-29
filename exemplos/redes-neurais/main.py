import numpy as np
from neural_network import Perceptron 

# 1. SEUS DADOS ORIGINAIS
X = np.array([
    [1,1], [0,1], [0,2], [1,0], [2,2],
    [4,1.5], [1.5,6], [3,5], [3,3], [6,4]
])

y = np.array([
    [1], [1], [1], [1], [1],
    [-1], [-1], [-1], [-1], [-1]
])

# 2. TRANSPOSIÇÃO DOS DADOS (O Ajuste Necessário)
# O seu X tem shape (10, 2). A classe espera (características, amostras), ou seja (2, 10).
X_treino = X.T 

# O seu y tem shape (10, 1). A classe usa self.d[0, k], então precisa ser (1, 10).
y_treino = y.T

# 3. INSTANCIANDO A CLASSE
# Definimos uma taxa de aprendizado (learning_rate). 0.1 é um ótimo valor padrão para começar.
taxa_aprendizado = 0.1 

meu_perceptron = Perceptron(X_train=X_treino, y_train=y_treino, learning_rate=taxa_aprendizado)

# 4. TREINANDO O MODELO
# Chamamos a função fit() que acabamos de limpar. Ela vai rodar até encontrar a reta ideal.
pesos_finais = meu_perceptron.fit()

print("\n--- Resultado Final ---")
print("Vetor de Pesos (w) ajustado:")
print(pesos_finais)