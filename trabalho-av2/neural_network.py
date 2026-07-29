import numpy as np

class Perceptron:
    def __init__(self, learning_rate=0.01, max_epochs=1000):
        # Aqui atendemos a exigência de adicionar o limite de épocas no Perceptron
        self.lr = learning_rate
        self.max_epochs = max_epochs
        self.w = None
        self.historico_erros = [] # Vai nos ajudar a plotar a Curva de Aprendizado depois

    def activation_function(self, u):
        # Função de ativação Degrau Bipolar (retorna 1 ou -1)
        return np.where(u >= 0, 1, -1)

    def fit(self, X_train, y_train):
        p, N = X_train.shape
        
        # Adicionando a linha do Bias (-1) na matriz de entrada
        X_train_bias = np.vstack((-np.ones((1, N)), X_train))
        
        # Inicializando os pesos (w) aleatoriamente
        self.w = np.random.random_sample((p + 1, 1)) - 0.5
        
        epochs = 0
        error_exists = True
        
        # Laço de treinamento AGORA possui a restrição de self.max_epochs
        while error_exists and epochs < self.max_epochs:
            error_exists = False
            erros_na_epoca = 0
            
            for k in range(N):
                x_k = X_train_bias[:, k].reshape(p + 1, 1)
                d_k = y_train[0, k] # Saída desejada
                
                u_k = (self.w.T @ x_k)[0, 0] # Potencial de ativação
                y_k = 1 if u_k >= 0 else -1  # Saída da rede
                
                e_k = d_k - y_k # Cálculo do erro
                
                # Se houve erro, atualiza os pesos
                if e_k != 0:
                    error_exists = True
                    erros_na_epoca += 1
                    # Regra de aprendizado do Perceptron
                    self.w = self.w + self.lr * e_k * x_k
            
            # Guardamos a quantidade de erros para a curva de aprendizado
            self.historico_erros.append(erros_na_epoca)
            epochs += 1

    def predict(self, X):
        # Adiciona o bias nos dados de teste para fazer a predição
        p, N = X.shape
        X_bias = np.vstack((-np.ones((1, N)), X))
        u = self.w.T @ X_bias
        return self.activation_function(u)


class Adaline:
    def __init__(self, learning_rate=0.001, precision=1e-5, max_epochs=1000):
        self.lr = learning_rate
        self.pr = precision
        self.max_epochs = max_epochs
        self.w = None
        self.historico_eqm = [] # Erro Quadrático Médio (Curva de Aprendizado)

    def activation_function(self, u):
        return np.where(u >= 0, 1, -1)

    def eqm(self, X_bias, y_train):
        # Calcula o Erro Quadrático Médio
        N = X_bias.shape[1]
        u = self.w.T @ X_bias
        erros = y_train - u
        return np.sum(erros**2) / (2 * N)
        
    def fit(self, X_train, y_train):
        p, N = X_train.shape
        X_train_bias = np.vstack((-np.ones((1, N)), X_train))
        self.w = np.random.random_sample((p + 1, 1)) - 0.5
        
        epochs = 0
        EQM_anterior = float('inf')
        EQM_atual = self.eqm(X_train_bias, y_train)
        
        self.historico_eqm.append(EQM_atual)
        
        # O Adaline para quando atinge as épocas OU a diferença do erro é menor que a precisão
        while epochs < self.max_epochs and abs(EQM_anterior - EQM_atual) > self.pr:
            EQM_anterior = EQM_atual
            
            for k in range(N):
                x_k = X_train_bias[:, k].reshape(p + 1, 1)
                d_k = y_train[0, k]
                
                u_k = (self.w.T @ x_k)[0, 0] # Adaline usa o u_k diretamente para calcular erro, não o y_k
                e_k = d_k - u_k
                
                # Regra Delta
                self.w = self.w + self.lr * e_k * x_k
            
            EQM_atual = self.eqm(X_train_bias, y_train)
            self.historico_eqm.append(EQM_atual)
            epochs += 1

    def predict(self, X):
        p, N = X.shape
        X_bias = np.vstack((-np.ones((1, N)), X))
        u = self.w.T @ X_bias
        return self.activation_function(u)
    
class MLP:
    def __init__(self, hidden_neurons=10, learning_rate=0.01, precision=1e-5, max_epochs=1000):
        # Hiperparâmetros exigidos[cite: 1]
        self.hidden_neurons = hidden_neurons
        self.lr = learning_rate
        self.pr = precision
        self.max_epochs = max_epochs
        
        self.W1 = None # Pesos da camada Oculta
        self.W2 = None # Pesos da camada de Saída
        self.historico_eqm = []
        
    def tanh(self, u):
        # Função de ativação Tangente Hiperbólica
        return np.tanh(u)
        
    def tanh_deriv(self, u):
        # Derivada da Tangente Hiperbólica (necessária para o Backpropagation)
        return 1.0 - np.tanh(u)**2
        
    def fit(self, X_train, y_train):
        p, N = X_train.shape
        
        # Inicializando os pesos com valores aleatórios pequenos (muito importante para o MLP)
        # O +1 é para incluir o peso do bias em cada camada
        self.W1 = np.random.randn(self.hidden_neurons, p + 1) * 0.1
        self.W2 = np.random.randn(1, self.hidden_neurons + 1) * 0.1
        
        epochs = 0
        EQM_anterior = float('inf')
        
        X_bias = np.vstack((-np.ones((1, N)), X_train))
        
        while epochs < self.max_epochs:
            eqm_epoca = 0
            
            # Treinamento amostra por amostra (Stochastic Gradient Descent)
            for k in range(N):
                x_k = X_bias[:, k].reshape(-1, 1)
                d_k = y_train[0, k]
                
                # --- FORWARD PASS (Propagação para frente) ---
                u1 = self.W1 @ x_k
                y1 = self.tanh(u1)
                
                # Adicionando o bias (-1) na saída da camada oculta para a próxima camada
                y1_bias = np.vstack((-np.ones((1, 1)), y1)) 
                
                u2 = self.W2 @ y1_bias
                y2 = self.tanh(u2)
                
                # --- BACKWARD PASS (Retropropagação do erro) ---
                e_k = d_k - y2
                eqm_epoca += e_k**2
                
                # Cálculo dos gradientes locais (Deltas)
                delta2 = e_k * self.tanh_deriv(u2)
                
                # O delta1 pega o erro da saída (delta2) e propaga para trás, 
                # ignorando a primeira coluna do W2, que é o peso do Bias (o bias não recebe erro de volta)
                delta1 = (self.W2[:, 1:].T @ delta2) * self.tanh_deriv(u1)
                
                # --- ATUALIZAÇÃO DOS PESOS ---
                self.W2 = self.W2 + self.lr * delta2 @ y1_bias.T
                self.W1 = self.W1 + self.lr * delta1 @ x_k.T
                
            # Erro Quadrático Médio da época
            eqm_epoca = (eqm_epoca / (2 * N))[0, 0]
            self.historico_eqm.append(eqm_epoca)
            
            # Critério de parada pela precisão
            if abs(EQM_anterior - eqm_epoca) < self.pr:
                break
                
            EQM_anterior = eqm_epoca
            epochs += 1
            
    def predict(self, X):
        p, N = X.shape
        X_bias = np.vstack((-np.ones((1, N)), X))
        
        # Forward pass direto em toda a matriz de uma vez (vetorizado para ser rápido)
        u1 = self.W1 @ X_bias
        y1 = self.tanh(u1)
        
        y1_bias = np.vstack((-np.ones((1, N)), y1))
        u2 = self.W2 @ y1_bias
        y2 = self.tanh(u2)
        
        # A saída final é transformada novamente em -1 ou 1 (degrau na saída contínua)
        return np.where(y2 >= 0, 1, -1)

class RBF:
    def __init__(self, num_centers=20):
        # O hiperparâmetro principal da RBF é a quantidade de centros radiais
        self.num_centers = num_centers
        self.centers = None
        self.sigma = None
        self.W = None # Pesos da camada de saída

    def _gaussian(self, X, c, sigma):
        # Calcula a distância euclidiana de todas as amostras X até um centro c
        # Aplica a função Gaussiana
        dist = np.linalg.norm(X - c, axis=0)
        return np.exp(-(dist**2) / (2 * (sigma**2)))

    def fit(self, X_train, y_train):
        p, N = X_train.shape
        
        # 1. ESCOLHA DOS CENTROS: 
        # Para simplificar e garantir a eficiência, vamos escolher aleatoriamente 
        # 'num_centers' amostras do próprio conjunto de treinamento para serem os centros.
        indices_aleatorios = np.random.choice(N, self.num_centers, replace=False)
        self.centers = X_train[:, indices_aleatorios]
        
        # 2. CÁLCULO DO SIGMA (Raio de influência):
        # Uma boa heurística é basear o sigma na distância máxima entre os centros escolhidos
        d_max = 0
        for i in range(self.num_centers):
            for j in range(self.num_centers):
                d = np.linalg.norm(self.centers[:, i] - self.centers[:, j])
                if d > d_max:
                    d_max = d
        # Formula padrão para o sigma da RBF
        self.sigma = d_max / np.sqrt(2 * self.num_centers)
        
        # Se o sigma for muito pequeno ou zero, definimos um valor mínimo para evitar divisão por zero
        if self.sigma < 1e-4:
            self.sigma = 0.1

        # 3. CONSTRUÇÃO DA MATRIZ G (Ativações da camada oculta):
        # A matriz G terá dimensões (N, num_centers)
        G = np.zeros((N, self.num_centers))
        for i in range(N):
            for j in range(self.num_centers):
                # X_train[:, i:i+1] garante que o vetor mantenha a dimensão (p, 1)
                x_k = X_train[:, i:i+1] 
                c_j = self.centers[:, j:j+1]
                G[i, j] = self._gaussian(x_k, c_j, self.sigma)[0]
                
        # Adicionando o termo de Bias à matriz G (coluna de -1s)
        G_bias = np.hstack((-np.ones((N, 1)), G))
        
        # 4. TREINAMENTO DA CAMADA DE SAÍDA:
        # A camada de saída é linear, então podemos calcular os pesos ótimos (W) 
        # diretamente usando a pseudoinversa de Moore-Penrose! Sem precisar de épocas.
        # W = (G^T * G)^-1 * G^T * d
        d = y_train.T # Transpondo o vetor de saída desejada
        self.W = np.linalg.pinv(G_bias) @ d

    def predict(self, X):
        p, N = X.shape
        G = np.zeros((N, self.num_centers))
        
        # Calcula as ativações para os dados de teste
        for i in range(N):
            for j in range(self.num_centers):
                x_k = X[:, i:i+1]
                c_j = self.centers[:, j:j+1]
                G[i, j] = self._gaussian(x_k, c_j, self.sigma)[0]
                
        G_bias = np.hstack((-np.ones((N, 1)), G))
        
        # Calcula a saída contínua
        u = G_bias @ self.W
        
        # Aplica o degrau para gerar classes 1 e -1
        # Transpomos a saída para manter o formato (1, N)
        return np.where(u.T >= 0, 1, -1)