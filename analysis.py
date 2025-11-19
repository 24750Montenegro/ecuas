"""
Análisis de Convergencia y Errores
"""

import numpy as np
from typing import Callable, List, Dict, Tuple
from methods import solve_ode


def calculate_absolute_error(y_numeric: np.ndarray, y_analytic: np.ndarray) -> np.ndarray:
    """
    Calcula el error absoluto: |y_numeric - y_analytic|
    
    Args:
        y_numeric: Solución numérica
        y_analytic: Solución analítica
    
    Returns:
        Array con errores absolutos
    """
    return np.abs(y_numeric - y_analytic)


def calculate_relative_error(y_numeric: np.ndarray, y_analytic: np.ndarray, 
                             epsilon: float = 1e-10) -> np.ndarray:
    """
    Calcula el error relativo: |y_numeric - y_analytic| / |y_analytic|
    
    Args:
        y_numeric: Solución numérica
        y_analytic: Solución analítica
        epsilon: Valor mínimo para evitar división por cero
    
    Returns:
        Array con errores relativos
    """
    denominator = np.maximum(np.abs(y_analytic), epsilon)
    return np.abs(y_numeric - y_analytic) / denominator


def calculate_max_error(y_numeric: np.ndarray, y_analytic: np.ndarray) -> float:
    """
    Calcula el error máximo en todo el dominio
    
    Args:
        y_numeric: Solución numérica
        y_analytic: Solución analítica
    
    Returns:
        Error máximo
    """
    abs_error = calculate_absolute_error(y_numeric, y_analytic)
    
    # Si es un sistema, calcular norma de error
    if abs_error.ndim > 1:
        # Norma L2 en cada punto temporal
        return np.max(np.linalg.norm(abs_error, axis=1))
    else:
        return np.max(abs_error)


def calculate_rms_error(y_numeric: np.ndarray, y_analytic: np.ndarray) -> float:
    """
    Calcula el error RMS (Root Mean Square)
    
    Args:
        y_numeric: Solución numérica
        y_analytic: Solución analítica
    
    Returns:
        Error RMS
    """
    error = y_numeric - y_analytic
    
    if error.ndim > 1:
        # Para sistemas, calcular RMS de la norma
        return np.sqrt(np.mean(np.sum(error**2, axis=1)))
    else:
        return np.sqrt(np.mean(error**2))


def convergence_study(method: str, f: Callable, t_span: Tuple[float, float],
                     y0: np.ndarray, y_analytic_func: Callable,
                     h_values: List[float]) -> Dict:
    """
    Realiza un estudio de convergencia para diferentes tamaños de paso
    
    Args:
        method: 'RK4' o 'AB2'
        f: Función que define la EDO
        t_span: Intervalo de tiempo
        y0: Condiciones iniciales
        y_analytic_func: Función que calcula la solución analítica
        h_values: Lista de tamaños de paso a probar
    
    Returns:
        Diccionario con resultados del estudio
    """
    results = {
        'h_values': h_values,
        'max_errors': [],
        'rms_errors': [],
        'execution_times': []
    }
    
    for h in h_values:
        # Resolver con el método numérico
        t_num, y_num, exec_time = solve_ode(method, f, t_span, y0, h)
        
        # Calcular solución analítica en los mismos puntos
        y_analytic = y_analytic_func(t_num)
        
        # Asegurar que tienen la misma forma
        if y_analytic.ndim == 1 and y_num.ndim == 2:
            y_analytic = y_analytic.reshape(-1, 1)
        
        # Calcular errores
        max_err = calculate_max_error(y_num, y_analytic)
        rms_err = calculate_rms_error(y_num, y_analytic)
        
        results['max_errors'].append(max_err)
        results['rms_errors'].append(rms_err)
        results['execution_times'].append(exec_time)
    
    # Convertir a arrays
    results['max_errors'] = np.array(results['max_errors'])
    results['rms_errors'] = np.array(results['rms_errors'])
    results['execution_times'] = np.array(results['execution_times'])
    
    # Estimar orden de convergencia
    results['convergence_order'] = estimate_convergence_order(
        np.array(h_values), results['max_errors']
    )
    
    return results


def estimate_convergence_order(h_values: np.ndarray, errors: np.ndarray) -> float:
    """
    Estima el orden de convergencia usando regresión log-log
    
    Error = C * h^p, donde p es el orden de convergencia
    log(Error) = log(C) + p * log(h)
    
    Args:
        h_values: Array de tamaños de paso
        errors: Array de errores correspondientes
    
    Returns:
        Orden de convergencia estimado
    """
    if len(h_values) < 2 or len(errors) < 2:
        return np.nan
    
    # Evitar logaritmo de cero
    valid_mask = (errors > 0) & (h_values > 0)
    if np.sum(valid_mask) < 2:
        return np.nan
    
    log_h = np.log(h_values[valid_mask])
    log_error = np.log(errors[valid_mask])
    
    # Regresión lineal: log(error) = a + p * log(h)
    coeffs = np.polyfit(log_h, log_error, 1)
    convergence_order = coeffs[0]
    
    return convergence_order


def compare_methods(methods: List[str], f: Callable, t_span: Tuple[float, float],
                   y0: np.ndarray, h: float, y_analytic_func: Callable = None) -> Dict:
    """
    Compara diferentes métodos numéricos
    
    Args:
        methods: Lista de nombres de métodos ['RK4', 'AB2']
        f: Función que define la EDO
        t_span: Intervalo de tiempo
        y0: Condiciones iniciales
        h: Tamaño de paso
        y_analytic_func: Función de solución analítica (opcional)
    
    Returns:
        Diccionario con resultados de cada método
    """
    results = {}
    
    for method in methods:
        t, y, exec_time = solve_ode(method, f, t_span, y0, h)
        
        method_result = {
            't': t,
            'y': y,
            'execution_time': exec_time
        }
        
        # Si hay solución analítica, calcular errores
        if y_analytic_func is not None:
            y_analytic = y_analytic_func(t)
            
            if y_analytic.ndim == 1 and y.ndim == 2:
                y_analytic = y_analytic.reshape(-1, 1)
            
            method_result['y_analytic'] = y_analytic
            method_result['abs_error'] = calculate_absolute_error(y, y_analytic)
            method_result['max_error'] = calculate_max_error(y, y_analytic)
            method_result['rms_error'] = calculate_rms_error(y, y_analytic)
        
        results[method] = method_result
    
    return results


def calculate_error_metrics(y_numeric: np.ndarray, y_analytic: np.ndarray) -> Dict:
    """
    Calcula múltiples métricas de error
    
    Args:
        y_numeric: Solución numérica
        y_analytic: Solución analítica
    
    Returns:
        Diccionario con diferentes métricas
    """
    abs_error = calculate_absolute_error(y_numeric, y_analytic)
    rel_error = calculate_relative_error(y_numeric, y_analytic)
    
    metrics = {
        'max_absolute_error': np.max(abs_error),
        'mean_absolute_error': np.mean(abs_error),
        'rms_error': calculate_rms_error(y_numeric, y_analytic),
        'max_relative_error': np.max(rel_error),
        'mean_relative_error': np.mean(rel_error)
    }
    
    return metrics
