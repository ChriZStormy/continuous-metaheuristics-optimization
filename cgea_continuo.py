import numpy as np 
import matplotlib.pyplot as plt
import matplotlib.animation as animation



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


config = {
    "Tamaño de la poblacion virtual": 100,
    "Tamaño del vector": 100,
    "Dimensionalidad": 2,
    "Funcion objetivo": sphere,
    "Umbral": 0.01,
    "Limite inferior": -5,
    "Limite superior": 5
}

mejor_binario, mejor_real, mejor_fitness, generaciones, historia = cgea_continuo(config)


print("✅ Mejor solución:", mejor_real)
print("✅ Fitness:", mejor_fitness)
print("✅ Generaciones:", generaciones)

# --- Configuración del gráfico ---
fig, ax = plt.subplots(figsize=(6,5))
ax.set_xlim(config["Limite inferior"], config["Limite superior"])
ax.set_ylim(config["Limite inferior"], config["Limite superior"])
ax.set_title(f"CGEA continuo sobre {config['Funcion objetivo'].__name__}")

# --- Crear el mapa de contorno de la función objetivo ---
X, Y = np.meshgrid(
    np.linspace(config["Limite inferior"], config["Limite superior"], 200),
    np.linspace(config["Limite inferior"], config["Limite superior"], 200)
)
Z = np.array([config["Funcion objetivo"]([x, y]) for x, y in zip(X.ravel(), Y.ravel())])
Z = Z.reshape(X.shape)
contour = ax.contourf(X, Y, Z, levels=50, cmap="viridis")
plt.colorbar(contour, ax=ax)

# --- Inicializar elementos de animación ---
scat, = ax.plot([], [], 'ro', markersize=6, label="Mejor solución")
trayectoria = np.array(historia)

# Línea punteada que seguirá el camino de la solución
linea_trayectoria, = ax.plot([], [], 'w--', linewidth=1.5, alpha=0.7, label="Trayectoria")

# Texto para mostrar el número de generación
texto_generacion = ax.text(
    0.02, 0.95, "", transform=ax.transAxes,
    fontsize=12, color="white", weight="bold",
    bbox=dict(facecolor='black', alpha=0.5, boxstyle='round,pad=0.3')
)

# --- Función de actualización por cuadro ---
def update(frame):
    puntos = trayectoria[:frame+1]
    
    # Actualizar posición del punto actual
    scat.set_data([puntos[-1, 0]], [puntos[-1, 1]])
    
    # Actualizar trayectoria punteada
    linea_trayectoria.set_data(puntos[:, 0], puntos[:, 1])
    
    # Actualizar texto de generación
    texto_generacion.set_text(f"Generación: {frame+1}/{len(historia)}")
    
    return scat, linea_trayectoria, texto_generacion

# --- Crear animación ---
ani = animation.FuncAnimation(
    fig, update, frames=len(historia), interval=1e-6, blit=True, repeat=False
)

plt.legend(loc="upper right")
plt.show()