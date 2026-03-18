import numpy as np
import matplotlib.pyplot as plt
import time 

# ==========================================
# PASSO 1: ORGANIZAÇÃO DOS DADOS
# ==========================================

# Carregando os dados. O delimitador padrão de CSV é vírgula.
# Como o professor indicou que as features estão nas linhas 1 e 2, e os rótulos na linha 3,
# a matriz lida terá formato (3, 50000).
dados_brutos = np.loadtxt("EMGsDataset.csv", delimiter=',')

# Separando as características (X) dos rótulos (y_labels)
# Pegamos as duas primeiras linhas e transpomos (.T) para ficar no formato (50000, 2)
X_mqo = dados_brutos[:2, :].T 
y_labels = dados_brutos[2, :]

N = X_mqo.shape[0] # 50000
p = X_mqo.shape[1] # 2
C = 5              # 5 classes (1 a 5)

# Criando a matriz Y (One-Hot Encoding) para o MQO.
# O script de exemplo do professor usa -1 para a classe não-alvo e 1 para a classe alvo.
Y_mqo = -1 * np.ones((N, C))
for i in range(N):
    classe_atual = int(y_labels[i]) - 1 # Subtrai 1 porque as classes vão de 1 a 5 e os índices de 0 a 4
    Y_mqo[i, classe_atual] = 1

# --- Atendendo às exigências do PDF ---
# Para o modelo MQO: X em R^(N x p) e Y em R^(N x C)
print(f"Dimensões para MQO: X={X_mqo.shape}, Y={Y_mqo.shape}")

# Para os modelos gaussianos bayesianos: X em R^(p x N) e Y em R^(C x N)
X_bayes = X_mqo.T
Y_bayes = Y_mqo.T
print(f"Dimensões para Bayes: X={X_bayes.shape}, Y={Y_bayes.shape}")


# ==========================================
# PASSO 2: VISUALIZAÇÃO DOS DADOS
# ==========================================
nomes_classes = ['Neutro', 'Sorriso', 'Sobrancelhas levantadas', 'Surpreso', 'Rabugento']
cores = ['blue', 'orange', 'green', 'red', 'purple']

plt.figure(figsize=(10, 8))

# Plotando cada classe separadamente para colocar cores e legendas corretas
for c in range(1, C + 1):
    # Encontra os índices onde o rótulo é igual à classe 'c'
    idx = (y_labels == c)
    
    # Plota o Sensor 1 no eixo X e o Sensor 2 no eixo Y
    plt.scatter(X_mqo[idx, 0], X_mqo[idx, 1], 
                c=cores[c-1], 
                label=nomes_classes[c-1], 
                alpha=0.5, 
                edgecolors='k')

'''
plt.title('Gráfico de Espalhamento - Sinais EMG')
plt.xlabel('Sensor 1 (Corrugador do Supercílio)')
plt.ylabel('Sensor 2 (Zigomático Maior)')
plt.legend()
plt.grid(True)
plt.show()
'''

# ==========================================
# PASSO 3: MODELO MQO TRADICIONAL
# ==========================================

class MQOTradicional:
    def __init__(self):
        # Aqui guardaremos a nossa matriz de pesos após o treinamento
        self.W_hat = None

    def fit(self, X_train, Y_train):
        """
        Treina o modelo encontrando os pesos W_hat.
        X_train: Matriz (N, p)
        Y_train: Matriz (N, C) com o One-Hot Encoding (-1 e 1)
        """
        N = X_train.shape[0]
        
        # Adicionando a coluna de 1s para o intercepto (bias)
        # X_train passa a ter dimensão (N, p+1)
        X_train_bias = np.hstack((np.ones((N, 1)), X_train))
        
        # Aplicando a equação normal: W = (X^T * X)^-1 * X^T * Y
        # Utilizamos o operador @ para multiplicação de matrizes no numpy
        self.W_hat = np.linalg.inv(X_train_bias.T @ X_train_bias) @ X_train_bias.T @ Y_train

    def predict(self, X_test):
        """
        Faz a predição para novos dados.
        Retorna um vetor com as classes preditas (1 a 5).
        """
        N = X_test.shape[0]
        
        # Precisamos adicionar o bias nos dados de teste também!
        X_test_bias = np.hstack((np.ones((N, 1)), X_test))
        
        # Multiplicamos as entradas pelos pesos encontrados no treinamento
        # O resultado é uma matriz (N, C) com valores contínuos
        Y_pred_continuo = X_test_bias @ self.W_hat
        
        # A classe escolhida será a coluna que tiver o maior valor.
        # np.argmax retorna o índice (0 a 4). Somamos 1 para voltar pro padrão (1 a 5).
        y_pred_classes = np.argmax(Y_pred_continuo, axis=1) + 1
        
        return y_pred_classes
    
# ==========================================
# PASSO 4.1: CLASSIFICADOR GAUSSIANO TRADICIONAL
# ==========================================

class GaussianoTradicional:
    def __init__(self):
        # Dicionários para guardar os parâmetros de cada classe 'c'
        self.medias = {}
        self.covariancias = {}
        self.priori = {}
        self.qtd_classes = 0

    def fit(self, X_train, Y_train):
        """
        Treina o modelo calculando a média e covariância para cada classe.
        ATENÇÃO ÀS DIMENSÕES (Exigência do PDF):
        X_train: (p, N) - Características nas linhas, amostras nas colunas
        Y_train: (C, N) - Classes nas linhas, amostras nas colunas
        """
        p, N = X_train.shape
        self.qtd_classes = Y_train.shape[0]

        for c in range(self.qtd_classes):
            # Encontra os índices das amostras que pertencem à classe 'c'
            # (onde a linha 'c' da matriz Y_train possui o valor 1)
            idx_c = Y_train[c, :] == 1
            
            # Filtra os dados apenas da classe atual
            X_c = X_train[:, idx_c] 
            N_c = X_c.shape[1]      

            # 1. Probabilidade a priori (frequência da classe)
            self.priori[c] = N_c / N

            # 2. Vetor de Médias (mu_k) -> média de cada linha (característica)
            # keepdims=True garante que o vetor continue com formato (p, 1) e não vire um array plano
            mu_c = np.mean(X_c, axis=1, keepdims=True)
            self.medias[c] = mu_c

            # 3. Matriz de Covariância (Sigma_k)
            # Centralizamos os dados subtraindo a média
            X_c_centrado = X_c - mu_c
            
            # Covariância Amostral = (X_centrado * X_centrado^T) / (N_c - 1)
            cov_c = (X_c_centrado @ X_c_centrado.T) / (N_c - 1)
            
            # --- SOLUÇÃO PARA A MATRIZ SINGULAR ---
            # Adiciona um epsilon minúsculo à diagonal principal para garantir a inversão
            cov_c += np.eye(p) * 1e-6
            
            self.covariancias[c] = cov_c

    def predict(self, X_test):
        """
        Faz a predição calculando a função discriminante para cada amostra.
        X_test: (p, N)
        Retorna: vetor com as predições (1 a 5)
        """
        p, N = X_test.shape
        
        # Matriz para guardar o 'score' de cada classe para cada amostra (C, N)
        scores = np.zeros((self.qtd_classes, N))

        for c in range(self.qtd_classes):
            mu_c = self.medias[c]
            cov_c = self.covariancias[c]
            priori_c = self.priori[c]

            # Inversa e Determinante da matriz de covariância
            inv_cov = np.linalg.inv(cov_c)
            det_cov = np.linalg.det(cov_c)

            # Centraliza as amostras de teste em relação à média da classe 'c'
            X_centrado = X_test - mu_c # Fica com dimensão (p, N)

            # Calcula o termo de distância de Mahalanobis: (x - mu)^T * Sigma^-1 * (x - mu)
            # Como queremos fazer isso para todas as 'N' amostras de uma vez sem usar um loop for,
            # fazemos operações vetorizadas no numpy:
            termo_distancia = np.sum((X_centrado.T @ inv_cov) * X_centrado.T, axis=1)

            # Função Discriminante g_k(x)
            g_c = -0.5 * np.log(det_cov) - 0.5 * termo_distancia + np.log(priori_c)
            
            scores[c, :] = g_c

        # A classe escolhida é a que obteve o maior valor na função discriminante
        y_pred_classes = np.argmax(scores, axis=0) + 1
        
        return y_pred_classes

# ==========================================
# PASSO 4.2: GAUSSIANO - COVARIÂNCIA DE TODO O CONJUNTO
# ==========================================

class GaussianoCovarianciaIgual:
    def __init__(self):
        self.medias = {}
        self.priori = {}
        self.cov_global = None
        self.qtd_classes = 0

    def fit(self, X_train, Y_train):
        p, N = X_train.shape
        self.qtd_classes = Y_train.shape[0]

        # 1. Calcula a Covariância de TODO o conjunto (ignorando classes)
        mu_global = np.mean(X_train, axis=1, keepdims=True)
        X_centrado_global = X_train - mu_global
        self.cov_global = (X_centrado_global @ X_centrado_global.T) / (N - 1)
        self.cov_global += np.eye(p) * 1e-6  # Proteção contra singularidade

        # 2. Calcula Médias e Priori para cada classe
        for c in range(self.qtd_classes):
            idx_c = Y_train[c, :] == 1
            X_c = X_train[:, idx_c]
            N_c = X_c.shape[1]

            self.priori[c] = N_c / N
            self.medias[c] = np.mean(X_c, axis=1, keepdims=True)

    def predict(self, X_test):
        p, N = X_test.shape
        scores = np.zeros((self.qtd_classes, N))

        # A matriz de covariância é a mesma para todas as classes!
        inv_cov = np.linalg.inv(self.cov_global)
        det_cov = np.linalg.det(self.cov_global)

        for c in range(self.qtd_classes):
            mu_c = self.medias[c]
            priori_c = self.priori[c]

            X_centrado = X_test - mu_c
            termo_distancia = np.sum((X_centrado.T @ inv_cov) * X_centrado.T, axis=1)

            # Função Discriminante
            g_c = -0.5 * np.log(det_cov) - 0.5 * termo_distancia + np.log(priori_c)
            scores[c, :] = g_c

        return np.argmax(scores, axis=0) + 1


# ==========================================
# PASSO 4.3: GAUSSIANO - COVARIÂNCIA AGREGADA (POOLED)
# ==========================================

class GaussianoCovarianciaAgregada:
    def __init__(self):
        self.medias = {}
        self.priori = {}
        self.cov_agregada = None
        self.qtd_classes = 0

    def fit(self, X_train, Y_train):
        p, N = X_train.shape
        self.qtd_classes = Y_train.shape[0]
        
        # Inicializa a matriz agregada com zeros
        self.cov_agregada = np.zeros((p, p))

        for c in range(self.qtd_classes):
            idx_c = Y_train[c, :] == 1
            X_c = X_train[:, idx_c]
            N_c = X_c.shape[1]

            self.priori[c] = N_c / N
            mu_c = np.mean(X_c, axis=1, keepdims=True)
            self.medias[c] = mu_c

            # Covariância da classe atual
            X_c_centrado = X_c - mu_c
            cov_c = (X_c_centrado @ X_c_centrado.T) / (N_c - 1)
            
            # Acumula na covariância agregada (ponderada pelos graus de liberdade N_c - 1)
            self.cov_agregada += cov_c * (N_c - 1)

        # Finaliza o cálculo da média ponderada
        self.cov_agregada /= (N - self.qtd_classes)
        self.cov_agregada += np.eye(p) * 1e-6 # Proteção

    def predict(self, X_test):
        p, N = X_test.shape
        scores = np.zeros((self.qtd_classes, N))

        inv_cov = np.linalg.inv(self.cov_agregada)
        det_cov = np.linalg.det(self.cov_agregada)

        for c in range(self.qtd_classes):
            mu_c = self.medias[c]
            priori_c = self.priori[c]

            X_centrado = X_test - mu_c
            termo_distancia = np.sum((X_centrado.T @ inv_cov) * X_centrado.T, axis=1)

            g_c = -0.5 * np.log(det_cov) - 0.5 * termo_distancia + np.log(priori_c)
            scores[c, :] = g_c

        return np.argmax(scores, axis=0) + 1

# ==========================================
# PASSO 4.4: CLASSIFICADOR DE BAYES INGÊNUO (NAIVE BAYES)
# ==========================================

class NaiveBayes:
    def __init__(self):
        self.medias = {}
        self.covariancias = {}
        self.priori = {}
        self.qtd_classes = 0

    def fit(self, X_train, Y_train):
        p, N = X_train.shape
        self.qtd_classes = Y_train.shape[0]

        for c in range(self.qtd_classes):
            idx_c = Y_train[c, :] == 1
            X_c = X_train[:, idx_c]
            N_c = X_c.shape[1]

            self.priori[c] = N_c / N
            mu_c = np.mean(X_c, axis=1, keepdims=True)
            self.medias[c] = mu_c

            X_c_centrado = X_c - mu_c
            cov_c = (X_c_centrado @ X_c_centrado.T) / (N_c - 1)
            
            # A "Ingenuidade": Extrai apenas a diagonal e zera o resto
            cov_c_diagonal = np.diag(np.diag(cov_c))
            
            # Proteção contra zeros absolutos na diagonal
            cov_c_diagonal += np.eye(p) * 1e-6
            self.covariancias[c] = cov_c_diagonal

    def predict(self, X_test):
        p, N = X_test.shape
        scores = np.zeros((self.qtd_classes, N))

        for c in range(self.qtd_classes):
            mu_c = self.medias[c]
            cov_c = self.covariancias[c]
            priori_c = self.priori[c]

            inv_cov = np.linalg.inv(cov_c)
            det_cov = np.linalg.det(cov_c)

            X_centrado = X_test - mu_c
            termo_distancia = np.sum((X_centrado.T @ inv_cov) * X_centrado.T, axis=1)

            g_c = -0.5 * np.log(det_cov) - 0.5 * termo_distancia + np.log(priori_c)
            scores[c, :] = g_c

        return np.argmax(scores, axis=0) + 1


# ==========================================
# PASSO 4.5: CLASSIFICADOR GAUSSIANO REGULARIZADO (FRIEDMAN)
# ==========================================

class GaussianoFriedman:
    def __init__(self, lmbda):
        self.lmbda = lmbda # Recebe o hiperparâmetro lambda
        self.medias = {}
        self.covariancias_reg = {}
        self.priori = {}
        self.qtd_classes = 0

    def fit(self, X_train, Y_train):
        p, N = X_train.shape
        self.qtd_classes = Y_train.shape[0]
        
        # Passo A: Calcular a Covariância Agregada primeiro
        cov_agregada = np.zeros((p, p))
        covariancias_individuais = {}
        
        for c in range(self.qtd_classes):
            idx_c = Y_train[c, :] == 1
            X_c = X_train[:, idx_c]
            N_c = X_c.shape[1]

            self.priori[c] = N_c / N
            mu_c = np.mean(X_c, axis=1, keepdims=True)
            self.medias[c] = mu_c

            X_c_centrado = X_c - mu_c
            cov_c = (X_c_centrado @ X_c_centrado.T) / (N_c - 1)
            
            covariancias_individuais[c] = cov_c
            cov_agregada += cov_c * (N_c - 1)
            
        cov_agregada /= (N - self.qtd_classes)

        # Passo B: Aplicar a equação de Friedman combinando as matrizes
        for c in range(self.qtd_classes):
            cov_c = covariancias_individuais[c]
            
            # Fórmula da Regularização
            cov_reg = (1 - self.lmbda) * cov_c + self.lmbda * cov_agregada
            cov_reg += np.eye(p) * 1e-6 # Nossa proteção padrão
            
            self.covariancias_reg[c] = cov_reg

    def predict(self, X_test):
        p, N = X_test.shape
        scores = np.zeros((self.qtd_classes, N))

        for c in range(self.qtd_classes):
            mu_c = self.medias[c]
            cov_reg = self.covariancias_reg[c]
            priori_c = self.priori[c]

            inv_cov = np.linalg.inv(cov_reg)
            det_cov = np.linalg.det(cov_reg)

            X_centrado = X_test - mu_c
            termo_distancia = np.sum((X_centrado.T @ inv_cov) * X_centrado.T, axis=1)

            g_c = -0.5 * np.log(det_cov) - 0.5 * termo_distancia + np.log(priori_c)
            scores[c, :] = g_c

        return np.argmax(scores, axis=0) + 1
    
# --- Testes de Sanidade ---
print("\nRótulos Reais:       ", y_labels[:10].astype(int))

modelo_mqo = MQOTradicional()
modelo_mqo.fit(X_mqo, Y_mqo)
print("MQO:                 ", modelo_mqo.predict(X_mqo)[:10])

modelo_gauss = GaussianoTradicional()
modelo_gauss.fit(X_bayes, Y_bayes)
print("Gauss Tradicional:   ", modelo_gauss.predict(X_bayes)[:10])

modelo_gci = GaussianoCovarianciaIgual()
modelo_gci.fit(X_bayes, Y_bayes)
print("Gauss Cov. Igual:    ", modelo_gci.predict(X_bayes)[:10])

modelo_gca = GaussianoCovarianciaAgregada()
modelo_gca.fit(X_bayes, Y_bayes)
print("Gauss Cov. Agregada: ", modelo_gca.predict(X_bayes)[:10])

modelo_nb = NaiveBayes()
modelo_nb.fit(X_bayes, Y_bayes)
print("Naive Bayes:         ", modelo_nb.predict(X_bayes)[:10])

# Testando com um lambda qualquer (ex: 0.5) apenas para ver se compila
modelo_friedman = GaussianoFriedman(lmbda=0.5)
modelo_friedman.fit(X_bayes, Y_bayes)
print("Friedman (L=0.5):    ", modelo_friedman.predict(X_bayes)[:10])

# ==========================================
# PASSO 4: K-FOLD CROSS VALIDATION (LAMBDA IDEAL)
# ==========================================

def encontrar_lambda_ideal(X, Y, lambdas, k=5):
    """
    Executa a validação cruzada K-Fold para encontrar o melhor hiperparâmetro.
    X: (p, N)
    Y: (C, N)
    """
    p, N = X.shape
    
    # Embaralhar os índices para garantir que os blocos sejam aleatórios e bem distribuídos
    # Fixamos a semente (seed) para o resultado ser sempre o mesmo quando você rodar
    np.random.seed(42)
    indices = np.random.permutation(N)
    tamanho_fold = N // k
    
    acuracias_medias = []
    
    print(f"\nIniciando {k}-Fold Cross Validation para encontrar o lambda ideal...")
    print("-" * 50)
    
    for lmbda in lambdas:
        acuracias_lmbda = []
        
        for i in range(k):
            # Separando os índices de Treino e Validação para este fold
            inicio_val = i * tamanho_fold
            fim_val = (i + 1) * tamanho_fold if i != k - 1 else N
            
            idx_val = indices[inicio_val:fim_val]
            # O treino é tudo o que não é validação (juntamos a parte de antes com a de depois)
            idx_train = np.concatenate((indices[:inicio_val], indices[fim_val:]))
            
            # Cortando as matrizes
            X_train, Y_train = X[:, idx_train], Y[:, idx_train]
            X_val, Y_val = X[:, idx_val], Y[:, idx_val]
            
            # Recuperando os rótulos reais de 1 a 5 para a validação
            y_val_reais = np.argmax(Y_val, axis=0) + 1
            
            # Treinando e prevendo com o Friedman
            modelo = GaussianoFriedman(lmbda=lmbda)
            modelo.fit(X_train, Y_train)
            y_pred = modelo.predict(X_val)
            
            # Calculando a taxa de acerto (Acurácia)
            acc = np.mean(y_val_reais == y_pred)
            acuracias_lmbda.append(acc)
            
        # Calcula a média dos 5 folds para este lambda específico
        media_acc = np.mean(acuracias_lmbda)
        acuracias_medias.append(media_acc)
        
        print(f"Lambda: {lmbda:<5} | Acurácia Média: {media_acc:.4f} ({media_acc * 100:.2f}%)")
        
    print("-" * 50)
    
    # Descobre quem foi o campeão
    melhor_idx = np.argmax(acuracias_medias)
    melhor_lambda = lambdas[melhor_idx]
    
    print(f"---> O MELHOR LAMBDA É: {melhor_lambda}")
    return melhor_lambda

# Lista de lambdas exigida no PDF
lista_lambdas = [0, 0.001, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]

# Chamando a função
lambda_ideal = encontrar_lambda_ideal(X_bayes, Y_bayes, lista_lambdas, k=5)


# ==========================================
# PASSO 5 E 6: SIMULAÇÃO DE MONTE CARLO (R=500)
# ==========================================

# Definindo parâmetros da simulação
R = 500
N_total = X_mqo.shape[0]
N_train = int(0.8 * N_total)

# Garanta que a variável lambda_ideal esteja com o valor que você encontrou:
lambda_ideal = 0.01 

# Dicionário para armazenar as acurácias de cada modelo ao longo das 500 rodadas
acuracias = {
    "MQO tradicional": [],
    "Classificador Gaussiano Tradicional": [],
    "Classificador Gaussiano (Cov. de todo cj. treino)": [],
    "Classificador Gaussiano (Cov. Agregada)": [],
    "Classificador de Bayes Ingênuo": [],
    f"Gaussiano Regularizado (Friedman L={lambda_ideal})": []
}

print(f"\nIniciando Simulação de Monte Carlo com R={R} rodadas...")
print("Isso pode levar alguns minutos. Pegue um café e aguarde! ☕")
start_time = time.time()

# O Laço de Monte Carlo
for rodada in range(R):
    if (rodada + 1) % 50 == 0:
        print(f"Rodada {rodada + 1}/{R} concluída...")

    # Particionamento Aleatório (80% Treino, 20% Teste)
    # np.random.permutation garante que o sorteio seja diferente a cada rodada
    indices = np.random.permutation(N_total)
    idx_train = indices[:N_train]
    idx_test = indices[N_train:]

    # ----------------------------------------------------
    # Preparando os lotes de dados com as dimensões corretas
    # ----------------------------------------------------
    
    # 1. Dados para o MQO (Amostras nas linhas)
    X_train_mqo, Y_train_mqo = X_mqo[idx_train, :], Y_mqo[idx_train, :]
    X_test_mqo, y_test_reais = X_mqo[idx_test, :], y_labels[idx_test]

    # 2. Dados para os Bayesianos (Amostras nas colunas)
    X_train_bayes, Y_train_bayes = X_bayes[:, idx_train], Y_bayes[:, idx_train]
    X_test_bayes = X_bayes[:, idx_test]

    # ----------------------------------------------------
    # Treinamento e Predição dos 6 Modelos
    # ----------------------------------------------------

    # 1. MQO
    modelo_mqo = MQOTradicional()
    modelo_mqo.fit(X_train_mqo, Y_train_mqo)
    pred_mqo = modelo_mqo.predict(X_test_mqo)
    acuracias["MQO tradicional"].append(np.mean(pred_mqo == y_test_reais))

    # 2. Gaussiano Tradicional
    modelo_gt = GaussianoTradicional()
    modelo_gt.fit(X_train_bayes, Y_train_bayes)
    pred_gt = modelo_gt.predict(X_test_bayes)
    acuracias["Classificador Gaussiano Tradicional"].append(np.mean(pred_gt == y_test_reais))

    # 3. Gaussiano Cov. Igual
    modelo_gci = GaussianoCovarianciaIgual()
    modelo_gci.fit(X_train_bayes, Y_train_bayes)
    pred_gci = modelo_gci.predict(X_test_bayes)
    acuracias["Classificador Gaussiano (Cov. de todo cj. treino)"].append(np.mean(pred_gci == y_test_reais))

    # 4. Gaussiano Cov. Agregada
    modelo_gca = GaussianoCovarianciaAgregada()
    modelo_gca.fit(X_train_bayes, Y_train_bayes)
    pred_gca = modelo_gca.predict(X_test_bayes)
    acuracias["Classificador Gaussiano (Cov. Agregada)"].append(np.mean(pred_gca == y_test_reais))

    # 5. Naive Bayes
    modelo_nb = NaiveBayes()
    modelo_nb.fit(X_train_bayes, Y_train_bayes)
    pred_nb = modelo_nb.predict(X_test_bayes)
    acuracias["Classificador de Bayes Ingênuo"].append(np.mean(pred_nb == y_test_reais))

    # 6. Friedman Regularizado
    modelo_friedman = GaussianoFriedman(lmbda=lambda_ideal)
    modelo_friedman.fit(X_train_bayes, Y_train_bayes)
    pred_friedman = modelo_friedman.predict(X_test_bayes)
    acuracias[f"Gaussiano Regularizado (Friedman L={lambda_ideal})"].append(np.mean(pred_friedman == y_test_reais))

end_time = time.time()
print(f"\nSimulação finalizada em {(end_time - start_time)/60:.2f} minutos!")


# ==========================================
# GERAÇÃO DA TABELA DE RESULTADOS
# ==========================================
print("\n" + "="*95)
# Formatando o cabeçalho para alinhar bonito no terminal
print(f"{'Modelos':<55} | {'Média':<7} | {'Desv-Pad':<8} | {'Maior':<7} | {'Menor':<7}")
print("="*95)

# Calculando as métricas estatísticas para cada lista de 500 acurácias
for nome_modelo, lista_acc in acuracias.items():
    media = np.mean(lista_acc)
    desvio = np.std(lista_acc)
    maior = np.max(lista_acc)
    menor = np.min(lista_acc)

    # Imprimindo as métricas formatadas com 4 casas decimais
    print(f"{nome_modelo:<55} | {media:.4f}  | {desvio:.4f}   | {maior:.4f}  | {menor:.4f}")
print("="*95)