"""
Métodos Numéricos para EDOs
Implementación de Runge-Kutta 4 y Adams-Bashforth 2
"""

import numpy as np
import time
from typing import Callable, Tuple


def rk4_step(f: Callable, t: float, y: np.ndarray, h: float) -> np.ndarray:
    """
    Realiza un paso del método Runge-Kutta 4
    
    Args:
        f: Función que define el sistema dy/dt = f(t, y)
        t: Tiempo actual
        y: Vector de estado actual
        h: Tamaño de paso
    
    Returns:
        Nuevo vector de estado
    """
    k1 = f(t, y)
    k2 = f(t + h/2, y + h*k1/2)
    k3 = f(t + h/2, y + h*k2/2)
    k4 = f(t + h, y + h*k3)
    
    return y + (h/6) * (k1 + 2*k2 + 2*k3 + k4)


def rk4_solve(f: Callable, t_span: Tuple[float, float], y0: np.ndarray, 
              h: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Resuelve un sistema de EDOs usando Runge-Kutta 4
    
    Args:
        f: Función que define dy/dt = f(t, y)
        t_span: Tupla (t_inicial, t_final)
        y0: Condiciones iniciales (array)
        h: Tamaño de paso
    
    Returns:
        t_array: Array de tiempos
        y_array: Array de soluciones (shape: [n_steps, n_equations])
        execution_time: Tiempo de ejecución en segundos
    """
    start_time = time.time()
    
    t0, tf = t_span
    n_steps = int(np.ceil((tf - t0) / h)) + 1
    t_array = np.linspace(t0, tf, n_steps)
    h_actual = t_array[1] - t_array[0]  # Ajustar h para que coincida con n_steps
    
    # Asegurar que y0 es array
    y0 = np.atleast_1d(y0)
    n_eq = len(y0)
    
    # Inicializar array de soluciones
    y_array = np.zeros((n_steps, n_eq))
    y_array[0] = y0
    
    # Iteración del método
    for i in range(n_steps - 1):
        y_array[i + 1] = rk4_step(f, t_array[i], y_array[i], h_actual)
    
    execution_time = time.time() - start_time
    
    return t_array, y_array, execution_time


def ab2_step(f: Callable, t_n: float, t_n_minus_1: float, 
             y_n: np.ndarray, f_n: np.ndarray, f_n_minus_1: np.ndarray, 
             h: float) -> np.ndarray:
    """
    Realiza un paso del método Adams-Bashforth 2
    
    Args:
        f: Función que define el sistema
        t_n: Tiempo actual
        t_n_minus_1: Tiempo anterior
        y_n: Estado actual
        f_n: f(t_n, y_n)
        f_n_minus_1: f(t_{n-1}, y_{n-1})
        h: Tamaño de paso
    
    Returns:
        Nuevo vector de estado
    """
    return y_n + (h/2) * (3*f_n - f_n_minus_1)


def ab2_solve(f: Callable, t_span: Tuple[float, float], y0: np.ndarray, 
              h: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Resuelve un sistema de EDOs usando Adams-Bashforth 2
    Usa RK4 para inicializar el primer paso
    
    Args:
        f: Función que define dy/dt = f(t, y)
        t_span: Tupla (t_inicial, t_final)
        y0: Condiciones iniciales (array)
        h: Tamaño de paso
    
    Returns:
        t_array: Array de tiempos
        y_array: Array de soluciones
        execution_time: Tiempo de ejecución en segundos
    """
    start_time = time.time()
    
    t0, tf = t_span
    n_steps = int(np.ceil((tf - t0) / h)) + 1
    t_array = np.linspace(t0, tf, n_steps)
    h_actual = t_array[1] - t_array[0]
    
    # Asegurar que y0 es array
    y0 = np.atleast_1d(y0)
    n_eq = len(y0)
    
    # Inicializar array de soluciones
    y_array = np.zeros((n_steps, n_eq))
    y_array[0] = y0
    
    if n_steps < 2:
        execution_time = time.time() - start_time
        return t_array, y_array, execution_time
    
    # Primer paso con RK4 para inicializar
    y_array[1] = rk4_step(f, t_array[0], y_array[0], h_actual)
    
    # Calcular f para los dos primeros puntos
    f_n_minus_1 = f(t_array[0], y_array[0])
    f_n = f(t_array[1], y_array[1])
    
    # AB2 para el resto de pasos
    for i in range(1, n_steps - 1):
        y_array[i + 1] = ab2_step(f, t_array[i], t_array[i-1], 
                                   y_array[i], f_n, f_n_minus_1, h_actual)
        
        # Actualizar f para el siguiente paso
        f_n_minus_1 = f_n
        f_n = f(t_array[i + 1], y_array[i + 1])
    
    execution_time = time.time() - start_time
    
    return t_array, y_array, execution_time


def solve_ode(method: str, f: Callable, t_span: Tuple[float, float], 
              y0: np.ndarray, h: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Interfaz unificada para resolver EDOs con diferentes métodos
    
    Args:
        method: 'RK4' o 'AB2'
        f: Función que define dy/dt = f(t, y)
        t_span: Tupla (t_inicial, t_final)
        y0: Condiciones iniciales
        h: Tamaño de paso
    
    Returns:
        t_array, y_array, execution_time
    """
    if method.upper() == 'RK4':
        return rk4_solve(f, t_span, y0, h)
    elif method.upper() == 'AB2':
        return ab2_solve(f, t_span, y0, h)
    else:
        raise ValueError(f"Método '{method}' no reconocido. Use 'RK4' o 'AB2'")
