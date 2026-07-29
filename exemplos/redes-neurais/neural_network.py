import matplotlib.pyplot as plt
import numpy as np


class Adaline:
    def __init__(self,X_train, y_train, learning_rate, precision, max_epochs):
        self.d = y_train
        self.p, self.N = X_train.shape
        self.w = np.random.random_sample((self.p+1,1))-.5
        self.line = None
        self.X_train = np.vstack((
            -np.ones((1,self.N)), X_train
        ))
        self.lr = learning_rate
        self.pr = precision
        self.max_epochs = max_epochs


        fig = plt.figure()
        self.ax = fig.add_subplot(1,1,1)    
        self.ax.scatter(X_train[0,y_train[0,:]==1],
                           X_train[1,y_train[0,:]==1],c='pink',
                           edgecolors='k')
        self.ax.scatter(X_train[0,y_train[0,:]==-1],
                           X_train[1,y_train[0,:]==-1],c='blue',
                           edgecolors='k')
        self.ax.set_xlim(-.5,6.5)
        self.ax.set_ylim(-.5,6.5)
        self.x1 = np.linspace(-1,7)
        self.plot_2dline()
    

    def eqm(self):
        eqm = 0
        for k in range(self.N):
            x_k = self.X_train[:,k].reshape(self.p+1,1)
            u_k = (self.w.T @ x_k)[0,0]
            d_k = self.d[0,k]
            eqm += (d_k - u_k)**2
        return eqm/(2*self.N)
        
    def fit(self):
        epochs = 0
        EQM1 = 1
        EQM2 = 0
        historico_eqm = []
        while epochs < self.max_epochs and abs(EQM1 - EQM2)>self.pr:
            EQM1 = self.eqm()
            historico_eqm.append(EQM1)
            for k in range(self.N):
                x_k = self.X_train[:,k].reshape(self.p+1,1)
                u_k = (self.w.T @ x_k)[0,0]
                d_k = self.d[0,k]
                e_k = d_k - u_k
                self.w = self.w + self.lr * e_k * x_k
            # plt.pause(.01)
            self.plot_2dline()
            EQM2 = self.eqm()
            epochs+=1
            self.ax.set_title(f"Época: {epochs}")
        self.plot_2dline(c='purple',lw=4)
        plt.figure(2)
        plt.plot(historico_eqm)
        plt.xlabel("Épocas")
        plt.ylabel("EQM")
        plt.title("Curva de aprendizado do modelo")
        plt.show()
    def predict(self):
        ...

    def plot_2dline(self,c = 'g', lw = 1):
        x2 = -self.w[1,0]/self.w[2,0]*self.x1 + self.w[0,0]/self.w[2,0]
        x2 = np.nan_to_num(x2)
        if self.line != None:
            self.line[0].remove()
        self.line = self.ax.plot(self.x1,x2,c=c, lw = lw)


class Perceptron:
    """
    Implementação de um Perceptron Simples com visualização gráfica 2D e 3D.
    Ideal para estudo do comportamento de separação linear e ajuste do vetor de pesos.
    """
    
    def __init__(self, X_train, y_train, learning_rate):
        # 1. PARÂMETROS DE APRENDIZADO E DADOS
        self.d = y_train                # Rótulos desejados (respostas corretas)
        self.lr = learning_rate         # Taxa de aprendizado (tamanho do passo da correção)
        self.p, self.N = X_train.shape  # p = número de características, N = número de amostras
        
        # Adicionando o termo de Bias (viés)
        # Empilhamos verticalmente (vstack) uma linha de -1s acima dos dados de entrada originais.
        self.X_train = np.vstack((
            -np.ones((1, self.N)), 
            X_train
        ))
        
        # 2. INICIALIZAÇÃO DOS PESOS
        # Inicializa o vetor de pesos (w) com valores aleatórios entre -0.5 e 0.5
        # O tamanho é p+1 para incluir a sinapse correspondente ao Bias.
        self.w = np.random.random_sample((self.p + 1, 1)) - 0.5
        
        # 3. CONFIGURAÇÃO GRÁFICA (MATPLOTLIB)
        self.line2d = None
        self.line3d = None
        fig = plt.figure()
        
        # --- Configuração do Gráfico 2D (Esquerda) ---
        self.ax_2d = fig.add_subplot(1, 2, 1)    
        
        # Plota os pontos da classe 1 (Rosa)
        self.ax_2d.scatter(X_train[0, y_train[0, :] == 1],
                           X_train[1, y_train[0, :] == 1], 
                           c='pink', edgecolors='k')
        
        # Plota os pontos da classe -1 (Azul)
        self.ax_2d.scatter(X_train[0, y_train[0, :] == -1],
                           X_train[1, y_train[0, :] == -1], 
                           c='blue', edgecolors='k')
        
        # Limites e eixo X do gráfico 2D
        self.ax_2d.set_xlim(-0.5, 6.5)
        self.ax_2d.set_ylim(-0.5, 6.5)
        self.x1 = np.linspace(-1, 7)
        self.plot_2dline() # Desenha a reta aleatória inicial
        
        # --- Configuração do Gráfico 3D (Direita) ---
        self.ax_3d = fig.add_subplot(1, 2, 2, projection='3d')
        
        # Desenha as linhas dos eixos X, Y e Z passando pela origem (0,0,0)
        self.ax_3d.plot([-5, 5], [0, 0], [0, 0], c='k', alpha=0.8)
        self.ax_3d.plot([0, 0], [-5, 5], [0, 0], c='k', alpha=0.8)
        self.ax_3d.plot([0, 0], [0, 0], [-5, 5], c='k', alpha=0.8)

        # Limites do gráfico 3D
        self.ax_3d.set_xlim(-2, 2)
        self.ax_3d.set_ylim(-2, 2)
        self.ax_3d.set_zlim(-2, 2)


    def plot_2dline(self, c='g'):
        """
        Calcula e desenha a reta de fronteira de decisão no gráfico 2D.
        A equação da reta é isolada para encontrar x2 em função de x1 e dos pesos.
        """
        # Equação: x2 = (-w1/w2)*x1 + (w0/w2)
        x2 = -self.w[1, 0] / self.w[2, 0] * self.x1 + self.w[0, 0] / self.w[2, 0]
        x2 = np.nan_to_num(x2) # Evita erro de divisão por zero
        
        # Remove a linha anterior para não poluir o gráfico
        if self.line2d is not None:
            self.line2d[0].remove()
            
        # Plota a nova reta
        self.line2d = self.ax_2d.plot(self.x1, x2, c=c)


    def plot3d_line(self, x):
        """
        Desenha os vetores da amostra atual (x) e dos pesos (w) no espaço 3D.
        Ajuda a visualizar o ângulo entre eles durante o treinamento.
        """
        # Limpa os vetores antigos
        if self.line3d is not None:
            self.line3d[0].remove()
            self.line3d2[0].remove()
            self.dot1.remove()
            self.dot2.remove()

        # Desenha o vetor da amostra x (Vermelho)
        self.line3d = self.ax_3d.plot([x[0, 0], 0], [x[1, 0], 0], [x[2, 0], 0], lw=3, c='r')
        self.dot1 = self.ax_3d.scatter(x[0, 0], x[1, 0], x[2, 0], s=70, color='r')

        # Desenha o vetor de pesos w (Mostarda)
        self.line3d2 = self.ax_3d.plot([self.w[0, 0], 0], [self.w[1, 0], 0], [self.w[2, 0], 0], lw=3, c='#BD8A2D')
        self.dot2 = self.ax_3d.scatter(self.w[0, 0], self.w[1, 0], self.w[2, 0], s=70, color='#BD8A2D')


    def activation_function(self, u):
        """
        Função de ativação degrau bipolar. 
        Retorna 1 se o potencial de ativação (u) for >= 0, e -1 caso contrário.
        """
        return 1 if u >= 0 else -1


    def fit(self):
        """
        Laço principal de treinamento do Perceptron.
        Executa até que não haja mais erros na classificação (error = False).
        """
        error = True
        epochs = 0
        
        while error:
            error = False # Assume que a época não terá erros no início
            
            # Passa por todas as N amostras de treinamento
            for k in range(self.N):
                
                # Prepara a amostra (x) e a resposta esperada (d)
                x_k = self.X_train[:, k].reshape(self.p + 1, 1)
                d_k = self.d[0, k]
                
                # 1. PASSO FEEDFORWARD (Cálculo da Saída)
                # u = (Vetor de pesos transposto) * (Vetor de entrada)
                u_k = (self.w.T @ x_k)[0, 0]
                y_k = self.activation_function(u_k)
                
                # 2. CÁLCULO DO ERRO
                e_k = d_k - y_k
                
                if e_k != 0:
                    error = True # Se errou, precisaremos de mais uma época
              
                # --- Atualização Visual ANTES da correção do peso ---
                if u_k >= 0:
                    self.ax_3d.set_title(f"u({k}) = {u_k:.5f}, " + r"$\alpha \leq 90^\circ$")
                else:
                    self.ax_3d.set_title(f"u({k}) = {u_k:.5f}, " + r"$\alpha > 90^\circ$")
                
                self.plot_2dline(c='k')
                self.ax_2d.set_title(f"u({k})= {y_k}, d({k})={d_k}, e({k})= {e_k} ")
                self.plot3d_line(x_k)
                
                # 3. REGRA DE APRENDIZADO DO PERCEPTRON (Correção)
                # w_novo = w_atual + taxa_aprendizado * erro * amostra_atual
                self.w = self.w + self.lr * e_k * x_k
                
                # --- Atualização Visual DEPOIS da correção do peso ---
                u_k = (self.w.T @ x_k)[0, 0]
                
                if u_k >= 0:
                    self.ax_3d.set_title(f"u({k}) = {u_k:.5f}, " + r"$\alpha \leq 90^\circ$")
                else:
                    self.ax_3d.set_title(f"u({k}) = {u_k:.5f}, " + r"$\alpha > 90^\circ$")
                
                self.plot_2dline(c='k')
                self.ax_2d.set_title(f"u({k})= {y_k}, d({k})={d_k}, e({k})= {e_k} ")
                self.plot3d_line(x_k)
                
                # Pausa para criar o efeito de animação no gráfico
                plt.pause(0.2)

            epochs += 1
            
        # Quando o loop while terminar (error == False), plota a reta final roxa
        self.plot_2dline(c='purple')
        plt.show()