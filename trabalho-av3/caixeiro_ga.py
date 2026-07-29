import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

class DroneTSP_GA:
    def __init__(self, points, origin, N, max_gen, pc, pm, Ne=2):
        self.points = points       # Array numpy com os pontos de destino [cite: 2]
        self.origin = origin       # Coordenadas da origem fixas [cite: 1, 2]
        self.num_points = len(points)
        self.N = N                 # Tamanho da população 
        self.max_gen = max_gen     # Máximo de gerações 
        self.pc = pc               # Probabilidade de crossover 
        self.pm = pm               # Probabilidade de mutação 
        self.Ne = Ne               # Tamanho do grupo de Elite (Elitismo) 
        
        # População inicial: Permutações dos índices dos pontos de destino 
        self.P = np.array([np.random.permutation(self.num_points) for _ in range(self.N)])
        self.fitness = np.zeros(self.N)
        self.evaluate_fitness()

    def evaluate_fitness(self):
        # Avalia a aptidão calculando a distância euclidiana total da rota 
        for i in range(self.N):
            route = self.P[i]
            
            # 1. Distância da Origem até o primeiro ponto da rota 
            dist_total = np.linalg.norm(self.origin - self.points[route[0]])
            
            # 2. Distâncias entre os pontos intermediários sequentialmente
            for j in range(self.num_points - 1):
                p1 = self.points[route[j]]
                p2 = self.points[route[j + 1]]
                dist_total += np.linalg.norm(p1 - p2)
                
            # 3. Distância do último ponto retornando para a Origem 
            dist_total += np.linalg.norm(self.points[route[-1]] - self.origin)
            
            self.fitness[i] = dist_total # Objetivo: Minimizar a distância 

    def selection(self, nst=3):
        # Operador de Seleção por Torneio (Modificado para Minimização) 
        S = np.empty((self.N, self.num_points), dtype=int)
        for i in range(self.N):
            indexes = np.random.permutation(self.N)[:nst]
            winner_index = indexes[np.argmin(self.fitness[indexes])]
            S[i] = np.copy(self.P[winner_index])
        self.P = np.copy(S)

    def crossover(self):
        # Recombinação por Ordem (Order Crossover - OX) para caminhos discretos 
        for i in range(0, self.N - 1, 2):
            if np.random.uniform() <= self.pc:
                p1 = self.P[i]
                p2 = self.P[i+1]
                
                pt1, pt2 = sorted(np.random.choice(self.num_points, 2, replace=False))
                
                c1 = np.full(self.num_points, -1)
                c2 = np.full(self.num_points, -1)
                
                # Propaga o segmento mapeado
                c1[pt1:pt2] = p1[pt1:pt2]
                c2[pt1:pt2] = p2[pt1:pt2]
                
                def fill_child(child, parent_donor):
                    curr_pos = pt2
                    for gene in parent_donor:
                        if gene not in child:
                            if curr_pos == self.num_points:
                                curr_pos = 0 
                            child[curr_pos] = gene
                            curr_pos += 1
                    return child

                self.P[i] = fill_child(c1, p2)
                self.P[i+1] = fill_child(c2, p1)

    def mutation(self):
        # Mutação por troca de posição (Swap Mutation) 
        for i in range(self.N):
            if np.random.uniform() <= self.pm:
                idx1, idx2 = np.random.choice(self.num_points, 2, replace=False)
                self.P[i, idx1], self.P[i, idx2] = self.P[i, idx2], self.P[i, idx1]

    def search(self, plot=False):
        gen = 0
        best_fitness = []
        mean_fitness = []
        
        global_best_route = None
        global_best_dist = float('inf')
        
        # Parâmetros de parada antecipada por estagnação 
        estagnacao_limite = 50
        geracoes_sem_melhora = 0

        while gen < self.max_gen:
            # --- PASSO 1 DO ELITISMO: Salvar os melhores cromossomos atuais ---
            elite_indices = np.argsort(self.fitness)[:self.Ne]
            elite_individuals = np.copy(self.P[elite_indices])
            
            # Aplicar operadores convencionais de evolução [cite: 3]
            self.selection()
            self.crossover()
            self.mutation()
            
            # Avaliação intermediária da nova prole [cite: 3]
            self.evaluate_fitness()
            
            # --- PASSO 2 DO ELITISMO: Substituir os piores indivíduos salvando a elite ---
            worst_indices = np.argsort(self.fitness)[-self.Ne:]
            self.P[worst_indices] = elite_individuals
            
            # Reavaliação final obrigatória para atualizar as métricas pós-elitismo
            self.evaluate_fitness()
            
            min_dist = np.min(self.fitness)
            best_fitness.append(min_dist)
            mean_fitness.append(np.mean(self.fitness))
            
            # Controle de convergência e atualização do melhor global
            if min_dist < global_best_dist:
                global_best_dist = min_dist
                best_index = np.argmin(self.fitness)
                global_best_route = np.copy(self.P[best_index])
                geracoes_sem_melhora = 0
            else:
                geracoes_sem_melhora += 1
                
            # Critério de Parada Antecipada (Estagnação da Solução Aceitável) 
            if geracoes_sem_melhora >= estagnacao_limite:
                break
                
            gen += 1

        if plot:
            self.plot_results(best_fitness, mean_fitness, global_best_route)
            
        return global_best_route, global_best_dist, gen

    def plot_results(self, best_fitness, mean_fitness, best_route):
        fig = plt.figure(figsize=(12, 5))
        
        # Histórico de Fitness [cite: 3]
        ax1 = fig.add_subplot(121)
        ax1.plot(best_fitness, label='Melhor Distância (Custo)', c='g')
        ax1.plot(mean_fitness, label='Distância Média da População', c='orange')
        ax1.set_title("Convergência do AG com Elitismo")
        ax1.set_xlabel("Gerações")
        ax1.set_ylabel("Distância total")
        ax1.legend()

        # Rota Espacial do Drone 
        ax2 = fig.add_subplot(122, projection='3d')
        route_points = self.points[best_route]
        full_route = np.vstack((self.origin, route_points, self.origin))
        
        ax2.plot(full_route[:,0], full_route[:,1], full_route[:,2], marker='o', c='b', markersize=4, alpha=0.6)
        ax2.scatter(self.origin[0], self.origin[1], self.origin[2], c='red', s=150, label='Origem Drone', marker='*')
        ax2.set_title("Trajetória 3D Otimizada")
        ax2.legend()
        plt.tight_layout()
        plt.show()

# --- SCRIPT DE EXPERIMENTAÇÃO (LAÇO FOR PARA ANÁLISE E MODA) ---
if __name__ == "__main__":
    # Carregamento e preparação inicial dos dados [cite: 2]
    df = pd.read_csv("CaixeiroGruposGA.csv", header=None)
    df.columns = ['X', 'Y', 'Z', 'Group']
    
    # Isola a coordenada de origem (Grupo 0) [cite: 1, 2]
    ponto_origem = df[df['Group'] == 0.0][['X', 'Y', 'Z']].values[0]

    # Amostragem estruturada de 10 pontos fixos para os grupos válidos (1 a 4) 
    df_regioes = df[df['Group'] > 0.0]
    sampled_df = df_regioes.groupby('Group').apply(lambda x: x.sample(10, random_state=42)).reset_index(drop=True)
    points_3d = sampled_df[['X', 'Y', 'Z']].values

    # Configuração do experimento em lote
    num_execucoes = 30
    historico_geracoes = []
    historico_distancias = []
    
    print(f"Executando experimento em lote ({num_execucoes} rodadas com Elitismo)...")
    
    for i in range(num_execucoes):
        ga = DroneTSP_GA(
            points=points_3d,
            origin=ponto_origem,
            N=100,         
            max_gen=500,   
            pc=0.8,        
            pm=0.01,
            Ne=2  # Mantém os 2 melhores indivíduos intactos por geração 
        )
        _, melhor_dist, gen_convergencia = ga.search(plot=False)
        
        historico_geracoes.append(gen_convergencia)
        historico_distancias.append(melhor_dist)
        print(f" > Rodada {i+1:02d}: Convertido na geração {gen_convergencia:03d} | Menor Custo: {melhor_dist:.2f}")

    # --- ANÁLISE ESTATÍSTICA PARA O RELATÓRIO ---
    # Cálculo da Moda usando a biblioteca padrão Counter 
    contador_geracoes = Counter(historico_geracoes)
    moda_geracoes, freq_moda = contador_geracoes.most_common(1)[0]
    
    media_distancia = np.mean(historico_distancias)
    melhor_distancia_global = np.min(historico_distancias)

    print("\n" + "="*45)
    print("      SUMÁRIO ESTATÍSTICO DO EXPERIMENTO     ")
    print("="*45)
    print(f"Melhor Distância Absoluta:       {melhor_distancia_global:.2f}")
    print(f"Custo Médio das Trajetórias:     {media_distancia:.2f}")
    print(f"Média de Gerações p/ Convergir:  {np.mean(historico_geracoes):.1f} gerações")
    print(f"Moda de Gerações p/ Solução:    {moda_geracoes} gerações (Apareceu {freq_moda} vezes)")
    print("="*45)

    # Execução demonstrativa final para exibição visual dos gráficos gráficos
    print("\nGerando gráficos da rota otimizada...")
    ga_visual = DroneTSP_GA(points=points_3d, origin=ponto_origem, N=100, max_gen=500, pc=0.8, pm=0.01, Ne=2)
    ga_visual.search(plot=True)