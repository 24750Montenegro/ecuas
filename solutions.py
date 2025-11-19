"""
Soluciones Analíticas de las EDOs
"""

import numpy as np
from typing import Callable


def solution_first_order(t: np.ndarray) -> np.ndarray:
    """
    Solución analítica de: dy/dt = -2*y + sin(t), y(0) = 1
    
    Solución: y(t) = e^(-2t) * (1 + (2*sin(t) - cos(t) + e^(2t))/5)
    
    Simplificando: y(t) = (1/5)*e^(-2t) + (2/5)*sin(t) - (1/5)*cos(t) + (1/5)
    O más simple: y(t) = (1/5)*(e^(-2t) + 2*sin(t) - cos(t) + 1)
    
    Args:
        t: Array de tiempos
    
    Returns:
        Array con valores de la solución
    """
    return (1/5) * np.exp(-2*t) * (5 + 2*np.sin(t) - np.cos(t) + np.exp(2*t))


def solution_second_order(t: np.ndarray) -> np.ndarray:
    """
    Solución analítica de: y'' + 4*y = cos(t), y(0) = 1, y'(0) = 0
    
    Solución: y(t) = (7/6)*cos(2t) + (1/3)*cos(t)
    
    Args:
        t: Array de tiempos
    
    Returns:
        Array con valores de y(t)
    """
    return (7/6) * np.cos(2*t) + (1/3) * np.cos(t)


def solution_second_order_derivative(t: np.ndarray) -> np.ndarray:
    """
    Derivada de la solución de segundo orden: y'(t)
    
    y'(t) = -(7/3)*sin(2t) - (1/3)*sin(t)
    
    Args:
        t: Array de tiempos
    
    Returns:
        Array con valores de y'(t)
    """
    return -(7/3) * np.sin(2*t) - (1/3) * np.sin(t)


def solution_linear_system(t: np.ndarray, mu: float = 1.0) -> tuple:
    """
    Solución analítica del sistema lineal:
    x' = y, y' = μ*y - x
    con x(0) = 0.1, y(0) = 0
    
    Autovalores: λ = (μ ± √(μ² - 4)) / 2
    
    Para μ = 1.0: λ = (1 ± √(-3)) / 2 = 0.5 ± i*√(3)/2
    
    Solución general con autovalores complejos:
    x(t) = e^(α*t) * (C1*cos(β*t) + C2*sin(β*t))
    y(t) = e^(α*t) * (D1*cos(β*t) + D2*sin(β*t))
    
    Args:
        t: Array de tiempos
        mu: Parámetro del sistema
    
    Returns:
        Tupla (x, y) con las soluciones
    """
    discriminant = mu**2 - 4
    
    if discriminant >= 0:
        # Autovalores reales
        lambda1 = (mu + np.sqrt(discriminant)) / 2
        lambda2 = (mu - np.sqrt(discriminant)) / 2
        
        # Para condiciones iniciales x(0)=0.1, y(0)=0
        # Solución depende de autovectores
        # Implementación simplificada
        c1 = 0.1
        c2 = 0.0
        
        x = c1 * np.exp(lambda1 * t) + c2 * np.exp(lambda2 * t)
        y = c1 * lambda1 * np.exp(lambda1 * t) + c2 * lambda2 * np.exp(lambda2 * t)
    else:
        # Autovalores complejos: α ± iβ
        alpha = mu / 2
        beta = np.sqrt(-discriminant) / 2
        
        # Con x(0) = 0.1, y(0) = 0
        # x(t) = e^(α*t) * [C1*cos(β*t) + C2*sin(β*t)]
        # y(t) = x'(t)
        
        C1 = 0.1
        C2 = 0.0  # Esto se ajusta según y(0) = 0
        
        # Recalcular C2 usando y(0) = x'(0) = 0
        # x'(0) = α*C1 + β*C2 = 0 → C2 = -α*C1/β
        if beta != 0:
            C2 = -alpha * C1 / beta
        
        exp_alpha_t = np.exp(alpha * t)
        cos_beta_t = np.cos(beta * t)
        sin_beta_t = np.sin(beta * t)
        
        x = exp_alpha_t * (C1 * cos_beta_t + C2 * sin_beta_t)
        
        # y = x' = α*e^(α*t)*(C1*cos(β*t) + C2*sin(β*t)) + 
        #          e^(α*t)*(-β*C1*sin(β*t) + β*C2*cos(β*t))
        y = exp_alpha_t * (
            alpha * (C1 * cos_beta_t + C2 * sin_beta_t) +
            beta * (-C1 * sin_beta_t + C2 * cos_beta_t)
        )
    
    return x, y


def has_analytical_solution(equation_name: str) -> bool:
    """
    Verifica si una ecuación tiene solución analítica
    
    Args:
        equation_name: Nombre de la ecuación
    
    Returns:
        True si tiene solución analítica
    """
    analytical_equations = [
        'first_order',
        'second_order',
        'linear_system'
    ]
    return equation_name.lower() in analytical_equations


def get_analytical_solution(equation_name: str, t: np.ndarray, **kwargs) -> np.ndarray:
    """
    Obtiene la solución analítica para una ecuación específica
    
    Args:
        equation_name: Nombre de la ecuación
        t: Array de tiempos
        **kwargs: Parámetros adicionales (ej: mu para sistema lineal)
    
    Returns:
        Array con la solución (puede ser 1D o 2D para sistemas)
    """
    if equation_name.lower() == 'first_order':
        return solution_first_order(t)
    
    elif equation_name.lower() == 'second_order':
        y = solution_second_order(t)
        y_prime = solution_second_order_derivative(t)
        return np.column_stack([y, y_prime])
    
    elif equation_name.lower() == 'linear_system':
        mu = kwargs.get('mu', 1.0)
        x, y = solution_linear_system(t, mu)
        return np.column_stack([x, y])
    
    else:
        raise ValueError(f"No hay solución analítica para '{equation_name}'")
