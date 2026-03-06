import numpy as np 
import matplotlib.pyplot as plt
import matplotlib.animation as animation

def create_pop(limite_siperior, limite_inferior, dimensionalidad, tamaño_poblacion):
    pop = np.random.rand(tamaño_poblacion, dimensionalidad)
    pop = limite_inferior + pop * (limite_siperior - limite_inferior)
    return pop

def umda(config):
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

def sphere(x):
    x = np.array(x)
    return np.sum(x**2)

def ackley(x):
    x = np.array(x)
    a, b, c = 20, 0.2, 2*np.pi
    d = len(x)
    return -a * np.exp(-b*np.sqrt(np.sum(x**2)/d)) - np.exp(np.sum(np.cos(c*x))/d) + a + np.e

def rastrigin(x):
    x = np.array(x)
    n = len(x)
    return 10*n + np.sum(x**2 - 10*np.cos(2*np.pi*x))

def bukin6(x):
    x = np.array(x)
    total = 0
    for i in range(len(x) - 1):
        total += 100 * np.sqrt(abs(x[i+1] - 0.01 * x[i]**2)) + 0.01 * abs(x[i] + 10)
    return total

def himmelblau(x):
    x = np.array(x)
    total = 0
    for i in range(len(x) - 1):
        xi, xj = x[i], x[i+1]
        total += (xi**2 + xj - 11)**2 + (xi + xj**2 - 7)**2
    return total

def eggholder(x):
    x = np.array(x)
    total = 0
    for i in range(len(x) - 1):
        xi, xj = x[i], x[i+1]
        total += -(xj + 47) * np.sin(np.sqrt(abs(xi/2 + (xj + 47)))) \
                 - xi * np.sin(np.sqrt(abs(xi - (xj + 47))))
    return total

config ={
    
    "Dimensionalidad": 2, 
    "Tamaño de la poblacion": 50, 
    "Número de mejores": 50, 
    "Iteraciones": 100, 
    "Limite superior": 100,
    "Limite inferior": -100,
    "Funcion objetivo": bukin6
}

# Supongamos que esta llamada ahora devuelve la historia de poblaciones
mejor, fitness_mejor, historia_poblaciones = umda(config) 

# La historia_poblaciones es una lista/array con todas las poblaciones.
# Por ejemplo: historia_poblaciones = [pop_gen_0, pop_gen_1, ..., pop_gen_N]
num_generaciones = len(historia_poblaciones)

print("✅ Fitness del mejor individuo:", fitness_mejor)
print("✅ Mejor solución encontrada:", mejor[:2], "(mostrando solo 2 primeras dimensiones)")
print(f"✅ Se animarán {num_generaciones} generaciones.")


li = config["Limite inferior"]
ls = config["Limite superior"]

# --- PASO 2: Configuración del Gráfico de Contorno ---

X, Y = np.meshgrid(np.linspace(li, ls, 300), np.linspace(li, ls, 300))
Z = np.zeros_like(X)

# Calcular Z aplicando la función objetivo a cada punto (X, Y)
# Solo se evalúan las dos primeras dimensiones. El resto se asume como 0 si D>2,
# o se ignora si la función lo maneja. Usaremos la aproximación común:
# Se crea un vector auxiliar de la dimensionalidad total, con X e Y como primeras componentes.
D = config["Dimensionalidad"]
vector_aux = np.zeros(D)
funcion_objetivo = config["Funcion objetivo"]   

for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        vector_aux[0] = X[i, j]
        vector_aux[1] = Y[i, j]
        # Si D > 2, el contorno muestra la sección donde las otras componentes son 0.
        Z[i, j] = funcion_objetivo(vector_aux) 



fig, ax = plt.subplots(figsize=(8, 6))
contour = ax.contourf(X, Y, Z, levels=50, cmap='viridis', alpha=0.7)
plt.colorbar(contour, ax=ax, label="Valor de la función objetivo (proyección 2D)")

# Configuración de ejes
ax.set_xlim(li, ls)
ax.set_ylim(li, ls)
ax.set_title(f"Evolución de UMDA/EDA (proyección 2D)\nDimensionalidad real: {config['Dimensionalidad']}")
ax.set_xlabel("Componente 1 (X₁)")
ax.set_ylabel("Componente 2 (X₂)")

# --- PASO 3: Inicialización de los Elementos Animados ---

# Scatter plot para la población (rojo, puntos pequeños)
# Inicialmente, estará vacío
scatter_pop = ax.scatter([], [], c='r', marker='o', s=20, label="Población") 

# Scatter plot para el mejor individuo de la generación (amarillo, punto grande)
punto_mejor_gen = ax.scatter([], [], c='yellow', marker='*', s=150, edgecolors='black', label="Mejor de la Generación") 

# Texto de la generación
texto_gen = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='black', fontsize=12,
                    bbox=dict(facecolor='white', alpha=0.7)) 

ax.legend(loc='lower left')


# --- PASO 4: Funciones de Animación ---

def init():
    """Función de inicialización para la animación."""
    scatter_pop.set_offsets(np.array([[], []]).T) # Vacía la población
    punto_mejor_gen.set_offsets(np.array([[], []]).T) # Vacía el mejor
    texto_gen.set_text('')
    return scatter_pop, punto_mejor_gen, texto_gen

def update(frame):
    """Función de actualización para cada frame (generación)."""
    
    # Obtener la población de la generación actual
    poblacion_actual = historia_poblaciones[frame]
    
    # 1. Trazar la población completa (solo las 2 primeras dimensiones)
    # np.c_ crea un array 2D con las coordenadas (x, y) de cada individuo
    scatter_pop.set_offsets(poblacion_actual[:, :2])
    
    # 2. Identificar y trazar el mejor individuo de la generación
    # Encontramos el índice del mejor en la población actual
    fitness_actual = [config["Funcion objetivo"](ind) for ind in poblacion_actual]
    idx_mejor = np.argmin(fitness_actual)
    mejor_actual = poblacion_actual[idx_mejor, :2]
    
    punto_mejor_gen.set_offsets(mejor_actual.reshape(1, 2)) # Un solo punto (x, y)

    # 3. Actualizar el texto
    texto_gen.set_text(f"Generación: {frame + 1}/{num_generaciones}")
    
    return scatter_pop, punto_mejor_gen, texto_gen # Devuelve los elementos a actualizar


# --- PASO 5: Crear y Mostrar la Animación ---

ani = animation.FuncAnimation(
    fig, update, frames=num_generaciones,
    init_func=init, blit=True, interval=500, repeat=False
)

plt.show()

# Para guardar la animación como MP4:
# ani.save('umda_poblacion.mp4', writer='ffmpeg', fps=10)