import numpy as np
import matplotlib.pyplot as plt

# Definindo parâmetros do algoritmo genético
pop_size = 100  # Tamanho da população
lchrome = 12  # Tamanho do cromossomo
gen = 0  # Geração atual
maxgen = 30  # Número máximo de gerações
p_cross = 0.8  # Probabilidade de cruzamento
p_mut = 0.01  # Probabilidade de mutação

# Função f(x)
def f(x):
    return 4 * (np.sin(5 * np.pi * x + 0.5) ** 6) * np.exp(np.log2((x - 0.8) ** 2 + 1e-12))

def Fitness(x_values):
    f_values = f(x_values)
    fitness_values = 1 / (f_values + 1e-12)  # Inverso da função f(x)
    return fitness_values

# Função de cruzamento (crossover)
def crossover(parent1, parent2):
    crossover_point = np.random.randint(1, lchrome)  # Ponto de cruzamento aleatório
    child1 = np.concatenate((parent1[:crossover_point], parent2[crossover_point:]))
    child2 = np.concatenate((parent2[:crossover_point], parent1[crossover_point:]))
    return child1, child2

# Função de mutação
def mutate(chromosome):
    mutation_points = np.random.rand(lchrome) < p_mut
    chromosome[mutation_points] = np.random.randint(0, 2, mutation_points.sum())
    return chromosome

# Inicialização da população
CHROME = np.random.randint(0, 2, (pop_size, lchrome))

# Salvar os cromossomos antes das mutações
x_values_before = np.sum(CHROME * (2 ** np.arange(lchrome)[::-1]), axis=1) / (2 ** lchrome - 1)
y_values_before = f(x_values_before)
mean_y_before = np.mean(y_values_before)

# Gerar valores para plotar a função f(x) antes das mutações
x_values = np.linspace(0, 1, 1000)
y_values = f(x_values)

# Plotar os cromossomos antes das mutações
plt.figure(figsize=(12, 6))
plt.plot(x_values, y_values, label='f(x)')
plt.scatter(x_values_before, y_values_before, color='blue', label='Antes das Mutações', alpha=0.5)
plt.title('Cromossomos Antes das Mutações')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.grid(True)
plt.show()

# Definir uma lista para armazenar a diferença de f(x) em cada geração
difference_f_values = []

# Loop principal do algoritmo genético
while gen < maxgen:
    # Avaliação de fitness
    x_values = np.sum(CHROME * (2 ** np.arange(lchrome)[::-1]), axis=1) / (2 ** lchrome - 1)
    fitness = Fitness(x_values)
    
    # Calcula a probabilidade de seleção de cada indivíduo baseado na sua aptidão
    selection_prob = fitness / np.sum(fitness)
    
    # Seleção dos pais usando a roleta viciada
    parent_indices = np.random.choice(np.arange(pop_size), size=(pop_size // 2, 2), replace=True, p=selection_prob)
    parents = CHROME[parent_indices]
    
    # Cruzamento e mutação dos indivíduos restantes
    offspring = []

    for parent1, parent2 in parents:
        if np.random.rand() < p_cross:
            child1, child2 = crossover(parent1, parent2)
            offspring.extend([child1, child2])
        else:
            offspring.extend([parent1, parent2])
    
    # Aplicar mutação nos novos descendentes
    offspring = [mutate(chromosome) for chromosome in offspring]
    
    # Substitua toda a população pelos descendentes
    CHROME = np.array(offspring)
    
    # Incremento do número de gerações
    gen += 1
    
    # Avaliar a diferença de f(x) antes e depois das mutações
    x_values_after = np.sum(CHROME * (2 ** np.arange(lchrome)[::-1]), axis=1) / (2 ** lchrome - 1)
    y_values_after = f(x_values_after)
    mean_y_after = np.mean(y_values_after)
    
    difference_mean = mean_y_after
    difference_f_values.append(difference_mean)

    # Salvar os cromossomos depois das mutações
    x_values_after = np.sum(CHROME * (2 ** np.arange(lchrome)[::-1]), axis=1) / (2 ** lchrome - 1)
    y_values_after = f(x_values_after)

    # Gerar valores para plotar a função f(x) depois das mutações
    x_values = np.linspace(0, 1, 1000)
    y_values = f(x_values)

    # Plotar os cromossomos depois das mutações
    plt.figure(figsize=(12, 6))
    plt.plot(x_values, y_values, label='f(x)')
    plt.scatter(x_values_after, y_values_after, color='red', label='Depois das Mutações', alpha=0.5)
    plt.title('Cromossomas Depois das Mutações (Geração {})'.format(gen))
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True)
    plt.show()

# Plotar a diferença de f(x) em relação às gerações
plt.figure(figsize=(8, 6))
plt.plot(range(maxgen), difference_f_values, color='green')
plt.title('Diferença de f(x) em relação às gerações')
plt.xlabel('Gerações')
plt.ylabel('Diferença de f(x)')
plt.grid(True)
plt.show()
