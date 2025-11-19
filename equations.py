"""
Definición de Ecuaciones Diferenciales
"""

import numpy as np
from typing import Callable


def first_order_ode(t: float, y: np.ndarray) -> np.ndarray:
    """
    ED de primer orden: dy/dt = -2*y + sin(t)
    
    Args:
        t: Tiempo
        y: Estado actual (escalar o array de tamaño 1)
    
    Returns:
        Derivada dy/dt
    """
    y_val = y[0] if isinstance(y, np.ndarray) else y
    return np.array([-2*y_val + np.sin(t)])


def second_order_ode(t: float, y: np.ndarray) -> np.ndarray:
    """
    ED de segundo orden convertida a sistema:
    y'' + 4*y = cos(t)
    
    Sistema:
    x1 = y
    x2 = y'
    
    x1' = x2
    x2' = -4*x1 + cos(t)
    
    Args:
        t: Tiempo
        y: Vector de estado [x1, x2] = [y, y']
    
    Returns:
        Vector de derivadas [x1', x2']
    """
    x1, x2 = y[0], y[1]
    dx1_dt = x2
    dx2_dt = -4*x1 + np.cos(t)
    return np.array([dx1_dt, dx2_dt])


def linear_system(mu: float = 1.0) -> Callable:
    """
    Sistema lineal 2x2:
    x' = y
    y' = μ*y - x
    
    Args:
        mu: Parámetro del sistema
    
    Returns:
        Función que define el sistema
    """
    def system(t: float, state: np.ndarray) -> np.ndarray:
        x, y = state[0], state[1]
        dx_dt = y
        dy_dt = mu*y - x
        return np.array([dx_dt, dy_dt])
    
    return system


def van_der_pol(mu: float = 1.0) -> Callable:
    """
    Oscilador de Van der Pol:
    x' = y
    y' = μ*(1 - x²)*y - x
    
    Args:
        mu: Parámetro que controla la no linealidad
    
    Returns:
        Función que define el sistema
    """
    def system(t: float, state: np.ndarray) -> np.ndarray:
        x, y = state[0], state[1]
        dx_dt = y
        dy_dt = mu * (1 - x**2) * y - x
        return np.array([dx_dt, dy_dt])
    
    return system


# Diccionario de ecuaciones disponibles
EQUATIONS = {
    'first_order': {
        'name': 'ED Primer Orden',
        'equation': 'dy/dt = -2y + sin(t)',
        'function': first_order_ode,
        'initial_conditions': np.array([1.0]),
        't_span': (0, 5),
        'has_analytical': True,
        'description': 'Ecuación diferencial ordinaria de primer orden lineal'
    },
    'second_order': {
        'name': 'ED Segundo Orden',
        'equation': "y'' + 4y = cos(t)",
        'function': second_order_ode,
        'initial_conditions': np.array([1.0, 0.0]),  # [y(0), y'(0)]
        't_span': (0, 10),
        'has_analytical': True,
        'description': 'Ecuación de segundo orden convertida a sistema 2x2'
    },
    'linear_system': {
        'name': 'Sistema Lineal 2x2',
        'equation': "x' = y, y' = μy - x",
        'function': linear_system,  # Función que retorna función
        'initial_conditions': np.array([0.1, 0.0]),
        't_span': (0, 20),
        'has_analytical': True,
        'description': 'Sistema lineal (linealización de Van der Pol)',
        'parameter': 'mu',
        'default_mu': 1.0
    },
    'van_der_pol': {
        'name': 'Van der Pol',
        'equation': "x' = y, y' = μ(1-x²)y - x",
        'function': van_der_pol,  # Función que retorna función
        'initial_conditions': np.array([2.0, 0.0]),
        't_span': (0, 30),
        'has_analytical': False,
        'description': 'Oscilador no lineal de Van der Pol',
        'parameter': 'mu',
        'default_mu': 1.0
    }
}


def get_equation(equation_name: str, **kwargs):
    """
    Obtiene la función de una ecuación específica
    
    Args:
        equation_name: Nombre de la ecuación
        **kwargs: Parámetros adicionales (ej: mu)
    
    Returns:
        Función que define la ecuación
    """
    if equation_name not in EQUATIONS:
        raise ValueError(f"Ecuación '{equation_name}' no encontrada")
    
    eq_info = EQUATIONS[equation_name]
    func = eq_info['function']
    
    # Si la función requiere parámetros (como mu), llamarla
    if 'parameter' in eq_info:
        param_name = eq_info['parameter']
        param_value = kwargs.get(param_name, eq_info.get(f'default_{param_name}', 1.0))
        return func(param_value)
    
    return func


def get_initial_conditions(equation_name: str):
    """Obtiene las condiciones iniciales por defecto"""
    return EQUATIONS[equation_name]['initial_conditions'].copy()


def get_time_span(equation_name: str):
    """Obtiene el intervalo de tiempo por defecto"""
    return EQUATIONS[equation_name]['t_span']
