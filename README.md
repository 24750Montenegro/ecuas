# Métodos Numéricos para EDOs

Aplicación web interactiva para resolver Ecuaciones Diferenciales Ordinarias usando **Runge-Kutta 4 (RK4)** y **Adams-Bashforth 2 (AB2)**.

![Universidad del Valle de Guatemala](https://www.uvg.edu.gt/wp-content/uploads/Logo_AF_CAMPUSCENTRAL-07.png)

## 🚀 Inicio Rápido

### 1. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 2. Ejecutar la aplicación

```bash
python app.py
```

### 3. Abrir en el navegador

Abre tu navegador en: **http://localhost:5000**

## 📊 Características

- ✅ Resolver 4 tipos de EDOs diferentes
- ✅ Comparar métodos RK4 vs AB2
- ✅ Visualización de soluciones y errores
- ✅ Retratos de fase para sistemas
- ✅ Métricas de precisión y eficiencia
- ✅ Interfaz interactiva en tiempo real

## 🧮 Ecuaciones Disponibles

1. **EDO Primer Orden Lineal**: dy/dt = -2y + sin(t)
2. **EDO Segundo Orden**: y'' + 4y = cos(t)
3. **Sistema Lineal 2×2**: x' = y, y' = μy - x
4. **Oscilador Van der Pol**: x' = y, y' = μ(1-x²)y - x

## 📦 Estructura del Proyecto

```
ecuas/
├── app.py              # Aplicación Flask principal
├── methods.py          # Implementación RK4 y AB2
├── equations.py        # Definición de EDOs
├── solutions.py        # Soluciones analíticas
├── analysis.py         # Cálculo de errores
├── requirements.txt    # Dependencias
├── templates/
│   └── index.html      # Interfaz web
└── static/
    └── style.css       # Estilos CSS
```

## 🛠️ Tecnologías

- **Flask**: Framework web
- **NumPy**: Cálculos numéricos
- **Matplotlib**: Visualización de gráficos
- **Bootstrap 5**: Interfaz de usuario
- **MathJax**: Renderizado de ecuaciones

## 👨‍💻 Autores

**Universidad del Valle de Guatemala**  
Métodos Numéricos - 2025

- Juan Montenegro - 24750
- Derek Coronado - 24732
- Adrian Penagos - 24914

## 📄 Licencia

Este proyecto es de uso académico.
