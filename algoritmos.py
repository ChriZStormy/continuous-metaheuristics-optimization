import numpy as np


# ==== Compacto genetico Continuo ====
def binario_a_real(cromosoma, li, ls, d):
    n = len(cromosoma)
    bits_por_variable = n // d
    reales = []

    for i in range(d):
        segmento = cromosoma[i * bits_por_variable:(i + 1) * bits_por_variable]
        decimal = 0
        for bit in segmento:
            decimal = (decimal << 1) | bit 
        real = li + (decimal / (2**bits_por_variable - 1)) * (ls - li)
        reales.append(real)

    return np.array(reales)

def cgea_continuo(config):
    tamaño_poblacion_virtual = config["Tamaño de la poblacion virtual"]
    n = config["Tamaño del vector"]
    funcion_objetivo = config["Funcion objetivo"]
    umbral = config["Umbral"]
    li = config["Limite inferior"]
    ls = config["Limite superior"]
    d = config["Dimensionalidad"]

    generaciones = 0
    p = np.full(n, 0.5)
    historia = []

    while not np.all((p == 0) | (p == 1)):
        generaciones += 1
        
        c1 = (np.random.rand(n) < p).astype(int)
        c2 = (np.random.rand(n) < p).astype(int)

        x1 = binario_a_real(c1, li, ls, d)
        x2 = binario_a_real(c2, li, ls, d)

        f1 = funcion_objetivo(x1)
        f2 = funcion_objetivo(x2)

        if f1 == f2:
            continue
        ganador, perdedor = (c1, c2) if f1 < f2 else (c2, c1)
    
        for i in range(n):
            if ganador[i] != perdedor[i]:
                if ganador[i] == 1:
                    p[i] += 1 / tamaño_poblacion_virtual
                else:
                    p[i] -= 1 / tamaño_poblacion_virtual
        
        p = np.clip(p, 0, 1)
        p[p < umbral] = 0
        p[p > 1 - umbral] = 1

        mejor_binario = (p > 0.5).astype(int)
        mejor_real = binario_a_real(mejor_binario, li, ls, d)
        historia.append(mejor_real)

    mejor_binario = (p > 0.5).astype(int)
    mejor_real = binario_a_real(mejor_binario, li, ls, d)
    mejor_fitness = funcion_objetivo(mejor_real)
    
    return mejor_binario, mejor_real, mejor_fitness, generaciones, historia

# ==== UMDE ====
def create_pop(limite_siperior, limite_inferior, dimensionalidad, tamaño_poblacion):
    pop = np.random.rand(tamaño_poblacion, dimensionalidad)
    pop = limite_inferior + pop * (limite_siperior - limite_inferior)
    return pop

def umde(config):
    d =  config["Dimensionalidad"]
    n = config["Tamaño de la poblacion"]
    n_mejores = config["Número de mejores"]
    iteraciones = config["Iteraciones"]
    ls =  config["Limite superior"]
    li = config["Limite inferior"]
    funcion_objetivo = config["Funcion objetivo"]
    fitness = []
    pop =  create_pop(ls, li, d, n)
    fitness = [funcion_objetivo(ind) for ind in pop]
    historia_mejores = []
    historia_poblaciones = []
    for i in range(iteraciones):
        idx =  np.argsort(fitness)
        mejores = pop[idx][:n_mejores]
        media = np.mean(mejores, axis=0)
        desviacion = np.std(mejores, axis=0)
        pop = np.random.randn(n, d) * desviacion + media
        pop = np.clip(pop, li, ls)
        fitness = [funcion_objetivo(ind) for ind in pop]
        historia_mejores.append(pop[np.argmin(fitness)])
        historia_poblaciones.append(pop.copy())


    idx =  np.argsort(fitness)
    mejores = pop[idx][:n_mejores]
    return mejores[0], funcion_objetivo(mejores[0]), historia_poblaciones 

## Simulated annealing 
def crear_solucion(config):
    return np.random.randint(config["li"], config["ls"], config["dimensionalidad"])

def crear_vecino(solucion, config):
    paso = config["paso"]
    vecino = [solucion[i] + np.random.uniform(paso[0], paso[1]) for i in range(len(solucion))]
    vecino = np.clip(vecino, config["li"], config["ls"])
    return np.array(vecino)

def simulated_annealing(config):
    temperatura = config["t_0"]
    temperatura_minima = config["t_min"]
    iteraciones_iniciales = config["iteraciones_iniciales"]
    factor_enfriamiento = config["alpha"]
    funcion_objetivo = config["funcion_objetivo"]
    solucion = crear_solucion(config)
    solucion_valor = funcion_objetivo(solucion)
    mejor_solucion = np.copy(solucion)
    mejor_valor = solucion_valor
    historial = [solucion.copy()] 
    while temperatura > temperatura_minima:
        for _ in range(iteraciones_iniciales):
            vecino = crear_vecino(solucion, config)
            vecino_valor = funcion_objetivo(vecino)
            if vecino_valor < solucion_valor:
                solucion, solucion_valor = vecino, vecino_valor
                if vecino_valor < mejor_valor:
                    mejor_solucion, mejor_valor = vecino, vecino_valor 
            else:
                delta = vecino_valor - solucion_valor 
                probabilidad = np.exp(-delta / temperatura)
                if np.random.rand() < probabilidad:
                    solucion, solucion_valor = vecino, vecino_valor
            historial.append(solucion.copy())
          
        temperatura *= factor_enfriamiento
    
    return mejor_solucion, mejor_valor, historial

## Nelder Mead
def create_population(n):
    population = np.random.rand(n+1, n,)
    return population

def nelder_mead(objetive_function, num_fun_calls, n, refl, expn, cntr, shrk):
    pop = create_population(n)
    num_evals = 0
    history = [pop.copy()]
    while num_evals < num_fun_calls:
        values = np.array([objetive_function(ind) for ind in pop])
        num_evals += len(pop)
        indices = np.argsort(values)
        pop = pop[indices] 
        best = pop[0]
        worst = pop[-1]
        best_value = objetive_function(best)
        worst_value = objetive_function(worst)  
        m =  np.sum(pop[:-1], axis=0) / n
        reflected = m + refl * (m - worst)
        reflected_value = objetive_function(reflected)
        num_evals += 1
        if(best_value < reflected_value < worst_value):
            pop[-1] = reflected
        else:
            if(reflected_value <= best_value):
                expanded = reflected + expn * (reflected - m)
                expanded_value = objetive_function(expanded)
                num_evals += 1
                if(expanded_value < reflected_value):
                    pop[-1] = expanded
                else:
                    pop[-1] = reflected
            else:
                b = True
                if(reflected_value >= worst_value):
                    c = cntr * reflected + (1 - cntr) * m
                    c_value = objetive_function(c)
                    num_evals += 1
                    if(c_value < reflected_value):
                        pop[-1] = c
                        b = False
                if(b):
                    for i in range(1, n+1):
                        pop[i] = best + shrk * (pop[i] - best) 
        history.append(pop.copy())
    return best_value, best, history

##Algoritmo Genetico 


def flip1(individuo):
    idx = np.random.randint(0, len(individuo))
    individuo[idx] = 1 - individuo[idx]
    return individuo

def un_punto(p1, p2):
    n = len(p1)
    punto = np.random.randint(1, n-1)
    h1 = np.concatenate([p1[:punto], p2[punto:]])
    h2 = np.concatenate([p2[:punto], p1[punto:]])
    return h1, h2

def dos_puntos(p1, p2):
    n = len(p1)
    p1_, p2_ = sorted(np.random.choice(range(1, n-1), 2, replace=False))
    h1 = np.concatenate([p1[:p1_], p2[p1_:p2_], p1[p2_:]])
    h2 = np.concatenate([p2[:p1_], p1[p1_:p2_], p2[p2_:]])
    return h1, h2

def torneo_binario(pop, fitness):
    i, j = np.random.choice(len(pop), 2, replace=False)
    return pop[i] if fitness[i] < fitness[j] else pop[j]

def ruleta(pop, fitness):
    inv_fit = 1 / (1 + np.array(fitness))
    probs = inv_fit / np.sum(inv_fit)
    idx = np.random.choice(len(pop), p=probs)
    return pop[idx]

def create_pop(n_individuos, n_bits, dim):
    total_bits = n_bits * dim 
    return np.random.randint(0, 2, (n_individuos, total_bits))


def binario_a_real(pop, n_vars, num_bits, li, ls):
    n_individuos = len(pop)
    pop_real = np.zeros((n_individuos, n_vars))

    for i in range(n_individuos):
        for v in range(n_vars):
       
            inicio = v * num_bits
            fin = (v + 1) * num_bits
            bits = pop[i, inicio:fin]
        
            decimal = int("".join(map(str, bits)), 2)
   
            real = li + (decimal / (2**num_bits - 1)) * (ls - li)
            pop_real[i, v] = real
    
    return pop_real
def algoritmo_genetico(config):
    num_bits = config["num_bits"]
    pop_size = config["pop_size"]
    generaciones = config["generaciones"]  
    dim = config["dim"]
    funcion_obj = config["funcion_obj"]
    seleccion = config["seleccion"]
    cruza = config["cruza"]
    mutacion = config["mutacion"]
    elitismo = config["elitismo"]
    li = config["limite_inferior"]
    ls = config["limite_superior"]
    
    pop = create_pop(pop_size, num_bits, dim)
    pop_real = binario_a_real(pop, dim, num_bits, li, ls)
    fitness = [funcion_obj(ind) for ind in pop_real]
    best_fitness = []
    best_solution = pop_real[np.argmin(fitness)].copy()
    
    history = []  # guardamos todas las poblaciones
    best_history = []  # guardamos el mejor de cada generación
    for g in range(generaciones):
        nueva_poblacion = []
        
        if elitismo:
            idx_best = np.argmin(fitness)
            mejor_individuo = pop[idx_best].copy()
            nueva_poblacion.append(mejor_individuo)
        
        while len(nueva_poblacion) < pop_size:
            p1 = seleccion(pop, fitness)
            p2 = seleccion(pop, fitness)
            h1, h2 = cruza(p1, p2)
            h1 = mutacion(h1)
            h2 = mutacion(h2)
            nueva_poblacion.append(h1)
            if len(nueva_poblacion) < pop_size:
                nueva_poblacion.append(h2)
        
        pop = np.array(nueva_poblacion)
        pop_real = binario_a_real(pop, dim, num_bits, li, ls)
        fitness = [funcion_obj(ind) for ind in pop_real]

        idx_best = np.argmin(fitness)
        if fitness[idx_best] < funcion_obj(best_solution):
            best_solution = pop_real[idx_best].copy()
        best_fitness.append(funcion_obj(best_solution))
        history.append(pop_real.copy())
        best_history.append(best_solution.copy())
    
    return best_solution, best_fitness, history, best_history