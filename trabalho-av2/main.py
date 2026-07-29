import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from neural_network import Perceptron, Adaline, MLP, RBF

# =====================================================================
# 1. LEITURA E ORGANIZAÇÃO DO CONJUNTO DE DADOS
# =====================================================================
def carregar_dados(caminho_arquivo='spiral_d.csv'):
    print(f"Carregando o conjunto de dados de {caminho_arquivo}...")
    dados = np.loadtxt(caminho_arquivo, delimiter=',')
    X = dados[:, :2].T 
    y = dados[:, 2].reshape(1, -1) 
    print(f"Dimensões de X: {X.shape} | Dimensões de y: {y.shape}\n")
    return X, y

# =====================================================================
# 2. FUNÇÕES DE VISUALIZAÇÃO E GRÁFICOS
# =====================================================================
def plotar_espalhamento(X, y):
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(6, 5))
    plt.scatter(X[0, y[0, :] == 1], X[1, y[0, :] == 1], c='pink', edgecolors='k', label='Classe 1')
    plt.scatter(X[0, y[0, :] != 1], X[1, y[0, :] != 1], c='blue', edgecolors='k', label='Classe -1')
    plt.title('Dataset Espiral')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.legend()
    plt.show()

def plotar_matriz_confusao(matriz, titulo):
    plt.figure(figsize=(5, 4))
    sns.heatmap(matriz, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Predito 1', 'Predito -1'], yticklabels=['Real 1', 'Real -1'])
    plt.title(titulo, fontweight='bold')
    plt.ylabel('Valores Reais')
    plt.xlabel('Valores Preditos')
    plt.tight_layout()
    plt.show()

def plotar_curva_aprendizado(historico, titulo):
    plt.figure(figsize=(6, 4))
    plt.plot(historico, color='purple', linewidth=2)
    plt.title(titulo, fontweight='bold')
    plt.xlabel('Épocas')
    plt.ylabel('Erro Quadrático Médio (EQM)')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# =====================================================================
# 3. FUNÇÕES DE CÁLCULO DE MÉTRICAS E PARTICIONAMENTO
# =====================================================================
def calcular_metricas_completas(y_true, y_pred, retornar_matriz=False):
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == -1) & (y_pred == -1))
    FP = np.sum((y_true == -1) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == -1))

    acc = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
    sens = TP / (TP + FN) if (TP + FN) > 0 else 0
    esp = TN / (TN + FP) if (TN + FP) > 0 else 0
    prec = TP / (TP + FP) if (TP + FP) > 0 else 0
    f1 = 2 * (prec * sens) / (prec + sens) if (prec + sens) > 0 else 0

    if retornar_matriz:
        matriz = np.array([[TP, FN], [FP, TN]])
        return acc, sens, esp, prec, f1, matriz
    return acc, sens, esp, prec, f1

def particionar_dados(X, y, proporcao_teste=0.2):
    N = X.shape[1]
    indices_embaralhados = np.random.permutation(N)
    qtd_teste = int(N * proporcao_teste)
    
    indices_teste = indices_embaralhados[:qtd_teste]
    indices_treino = indices_embaralhados[qtd_teste:]
    
    return X[:, indices_treino], X[:, indices_teste], y[:, indices_treino], y[:, indices_teste]

# =====================================================================
# 4. ROTINAS DE EXECUÇÃO DAS ETAPAS DO TRABALHO
# =====================================================================
def executar_teste_basico(X, y):
    print("\n--- [ITEM 3] Teste Básico Modelos Lineares e Não-Lineares ---")
    
    # Perceptron
    perc = Perceptron(learning_rate=0.01, max_epochs=200)
    perc.fit(X, y)
    acc_perc = calcular_metricas_completas(y, perc.predict(X))[0]
    print(f"Perceptron Simples: {acc_perc * 100:.2f}%")

    # ADALINE
    ada = Adaline(learning_rate=0.001, precision=1e-5, max_epochs=200)
    ada.fit(X, y)
    acc_ada = calcular_metricas_completas(y, ada.predict(X))[0]
    print(f"ADALINE: {acc_ada * 100:.2f}%")

    # MLP
    mlp = MLP(hidden_neurons=15, learning_rate=0.05, precision=1e-6, max_epochs=2000)
    mlp.fit(X, y)
    acc_mlp = calcular_metricas_completas(y, mlp.predict(X))[0]
    print(f"MLP: {acc_mlp * 100:.2f}%")

    # RBF
    rbf = RBF(num_centers=80)
    rbf.fit(X, y)
    acc_rbf = calcular_metricas_completas(y, rbf.predict(X))[0]
    print(f"RBF: {acc_rbf * 100:.2f}%")

def executar_analise_fitting(X, y):
    print("\n--- [ITEM 4] Análise de Underfitting e Overfitting ---")
    
    # 1. MLP UNDERFITTING
    mlp_u = MLP(hidden_neurons=2, learning_rate=0.01, precision=1e-6, max_epochs=50)
    mlp_u.fit(X, y)
    acc_u, sens_u, esp_u, _, _, mat_u = calcular_metricas_completas(y, mlp_u.predict(X), True)
    plotar_curva_aprendizado(mlp_u.historico_eqm, "MLP Underfitting")
    plotar_matriz_confusao(mat_u, f"MLP Under (Acc: {acc_u:.2f})")

    # 2. MLP OVERFITTING
    mlp_o = MLP(hidden_neurons=100, learning_rate=0.05, precision=1e-8, max_epochs=3000)
    mlp_o.fit(X, y)
    acc_o, sens_o, esp_o, _, _, mat_o = calcular_metricas_completas(y, mlp_o.predict(X), True)
    plotar_curva_aprendizado(mlp_o.historico_eqm, "MLP Overfitting")
    plotar_matriz_confusao(mat_o, f"MLP Over (Acc: {acc_o:.2f})")

    # 3. RBF UNDERFITTING
    rbf_u = RBF(num_centers=2)
    rbf_u.fit(X, y)
    acc_ru, sens_ru, esp_ru, _, _, mat_ru = calcular_metricas_completas(y, rbf_u.predict(X), True)
    plotar_matriz_confusao(mat_ru, f"RBF Under (Acc: {acc_ru:.2f})")

    # 4. RBF OVERFITTING
    rbf_o = RBF(num_centers=600)
    rbf_o.fit(X, y)
    acc_ro, sens_ro, esp_ro, _, _, mat_ro = calcular_metricas_completas(y, rbf_o.predict(X), True)
    plotar_matriz_confusao(mat_ro, f"RBF Over (Acc: {acc_ro:.2f})")

def executar_monte_carlo(X, y, R=500):
    print(f"\n--- [ITEM 5 E 6] Simulação de Monte Carlo ({R} Rodadas) ---")
    
    historico = {nome: {'acc': [], 'sens': [], 'esp': [], 'prec': [], 'f1': []} 
                 for nome in ['Perceptron', 'ADALINE', 'MLP', 'RBF']}

    # Dicionário para rastrear APENAS os casos extremos (Item 6)
    # Vamos usar a Acurácia como métrica guia para definir o "Melhor" e "Pior" modelo geral
    extremos = {
        nome: {
            'max_acc': -1.0, 'min_acc': 2.0,
            'matriz_max': None, 'matriz_min': None,
            'curva_max': None, 'curva_min': None
        } for nome in ['Perceptron', 'ADALINE', 'MLP', 'RBF']
    }

    for i in range(R):
        if (i + 1) % 50 == 0: print(f"Progresso: Rodada {i + 1}/{R}...")
        
        X_tr, X_te, y_tr, y_te = particionar_dados(X, y, 0.2)
        
        modelos = {
            'Perceptron': Perceptron(learning_rate=0.01, max_epochs=100),
            'ADALINE': Adaline(learning_rate=0.001, precision=1e-5, max_epochs=100),
            'MLP': MLP(hidden_neurons=15, learning_rate=0.05, precision=1e-6, max_epochs=200),
            'RBF': RBF(num_centers=80)
        }
        
        for nome, modelo in modelos.items():
            modelo.fit(X_tr, y_tr)
            y_pred = modelo.predict(X_te)
            
            # Note que ativamos o retornar_matriz=True aqui
            acc, sens, esp, prec, f1, matriz = calcular_metricas_completas(y_te, y_pred, retornar_matriz=True)
            
            # --- LÓGICA DO ITEM 6: ATUALIZAÇÃO DOS EXTREMOS ---
            if acc > extremos[nome]['max_acc']:
                extremos[nome]['max_acc'] = acc
                extremos[nome]['matriz_max'] = matriz
                # Tenta pegar o histórico de erros (EQM). RBF não tem, então retorna None
                extremos[nome]['curva_max'] = getattr(modelo, 'historico_eqm', getattr(modelo, 'historico_erros', None))
                
            if acc < extremos[nome]['min_acc']:
                extremos[nome]['min_acc'] = acc
                extremos[nome]['matriz_min'] = matriz
                extremos[nome]['curva_min'] = getattr(modelo, 'historico_eqm', getattr(modelo, 'historico_erros', None))
            
            # Salvando no histórico para o Item 7
            historico[nome]['acc'].append(acc)
            historico[nome]['sens'].append(sens)
            historico[nome]['esp'].append(esp)
            historico[nome]['prec'].append(prec)
            historico[nome]['f1'].append(f1)
            
    print("Simulação concluída!")
    return historico, extremos # Agora retornamos os extremos também

# =====================================================================
# 5. ESTATÍSTICAS E GRÁFICOS DO MONTE CARLO (Itens 6 e 7)
# =====================================================================
def exibir_tabelas_estatisticas(historico):
    """ Imprime no console as tabelas estatísticas exigidas no Item 7 """
    metricas_nomes = {'acc': 'Acurácia', 'sens': 'Sensibilidade', 
                      'esp': 'Especificidade', 'prec': 'Precisão', 'f1': 'F1-Score'}
    
    print("\n" + "="*60)
    print("TABELAS ESTATÍSTICAS - SIMULAÇÃO DE MONTE CARLO (ITEM 7)")
    print("="*60)

    # O professor pediu uma tabela para CADA métrica
    for chave_metrica, nome_metrica in metricas_nomes.items():
        print(f"\n---> Tabela de {nome_metrica.upper()} <---")
        print(f"{'Modelo':<15} | {'Média':<8} | {'Desvio-Pad.':<11} | {'Maior':<8} | {'Menor':<8}")
        print("-" * 60)
        
        for modelo, resultados in historico.items():
            dados = resultados[chave_metrica]
            media = np.mean(dados)
            desvio = np.std(dados)
            maior = np.max(dados)
            menor = np.min(dados)
            
            # Formatando com 4 casas decimais para ficar com cara de relatório científico
            print(f"{modelo:<15} | {media:.4f}   | {desvio:.4f}      | {maior:.4f}   | {menor:.4f}")
        print("-" * 60)

def plotar_boxplots_acuracia(historico):
    """ Plota Boxplots da Acurácia de todos os modelos lado a lado """
    # Extraindo os dados de acurácia de cada modelo
    dados_plot = [
        historico['Perceptron']['acc'],
        historico['ADALINE']['acc'],
        historico['MLP']['acc'],
        historico['RBF']['acc']
    ]
    
    plt.figure(figsize=(8, 6))
    sns.set_theme(style="whitegrid")
    
    # Criando o boxplot
    sns.boxplot(data=dados_plot, palette="Set2")
    
    # Ajustando os rótulos do eixo X para os nomes dos modelos
    plt.xticks(ticks=[0, 1, 2, 3], labels=['Perceptron', 'ADALINE', 'MLP', 'RBF'])
    
    plt.title('Distribuição da Acurácia nas Simulações de Monte Carlo', fontweight='bold', fontsize=14)
    plt.ylabel('Acurácia')
    plt.xlabel('Modelos')
    plt.tight_layout()
    plt.show()

def exibir_extremos_item_6(extremos):
    """ Plota as matrizes e curvas dos piores e melhores casos de cada modelo """
    print("\n" + "="*60)
    print("GERANDO GRÁFICOS DOS CASOS EXTREMOS (ITEM 6)")
    print("="*60)
    
    for modelo, dados in extremos.items():
        print(f"\nExibindo extremos para: {modelo}")
        
        # Pior Caso
        plotar_matriz_confusao(dados['matriz_min'], f"{modelo} - PIOR Caso (Acc: {dados['min_acc']:.4f})")
        if dados['curva_min'] is not None:
            plotar_curva_aprendizado(dados['curva_min'], f"Curva PIOR Caso - {modelo}")
            
        # Melhor Caso
        plotar_matriz_confusao(dados['matriz_max'], f"{modelo} - MELHOR Caso (Acc: {dados['max_acc']:.4f})")
        if dados['curva_max'] is not None:
            plotar_curva_aprendizado(dados['curva_max'], f"Curva MELHOR Caso - {modelo}")

# =====================================================================
# BLOCO PRINCIPAL (MAIN)
# =====================================================================
if __name__ == "__main__":
    # 1. Carrega os dados
    X_total, y_total = carregar_dados()
    
    # 2. Escolha o que deseja executar comentando/descomentando as linhas abaixo:
    
    plotar_espalhamento(X_total, y_total)
    
    # executar_teste_basico(X_total, y_total)
    
    # executar_analise_fitting(X_total, y_total)
    
    # 3. Roda a simulação e guarda o dicionário e os extremos
    historico_resultados, extremos_resultados = executar_monte_carlo(X_total, y_total, R=500)
    
    #exibir_tabelas_estatisticas(historico_resultados)
    
    #plotar_boxplots_acuracia(historico_resultados)
    
    #exibir_extremos_item_6(extremos_resultados)