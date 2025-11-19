from flask import Flask, render_template, request, jsonify
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
from methods import solve_ode
from equations import get_equation, EQUATIONS
from solutions import get_analytical_solution
from analysis import calculate_error_metrics
import time

app = Flask(__name__)

@app.route('/')
def index():
    """Página principal unificada"""
    return render_template('index.html')

@app.route('/api/solve', methods=['POST'])
def solve():
    """API endpoint para resolver una ecuación con un método"""
    try:
        data = request.json
        eq_name = data.get('equation', 'first_order')
        method = data.get('method', 'RK4')
        h = float(data.get('h', 0.1))
        mu = float(data.get('mu', 1.0))
        
        # Obtener ecuación
        eq_info = EQUATIONS.get(eq_name)
        if not eq_info:
            return jsonify({'success': False, 'error': 'Ecuación no encontrada'})
        
        # Función diferencial
        if 'parameter' in eq_info:
            f = get_equation(eq_name, mu=mu)
        else:
            f = get_equation(eq_name)
        
        # Resolver
        t_span = eq_info['t_span']
        y0 = eq_info['initial_conditions']
        
        start_time = time.time()
        t, y, _ = solve_ode(method, f, t_span, y0, h)
        execution_time = (time.time() - start_time) * 1000
        
        # Calcular errores si hay solución analítica
        metrics = None
        if eq_info['has_analytical']:
            if 'parameter' in eq_info:
                y_true = get_analytical_solution(eq_name, t, mu=mu)
            else:
                y_true = get_analytical_solution(eq_name, t)
            
            if y_true is not None:
                metrics = calculate_error_metrics(y, y_true)
        
        # Generar gráficos
        plots = generate_plots(t, y, eq_name, eq_info, method, mu)
        
        return jsonify({
            'success': True,
            'execution_time': execution_time,
            'n_steps': len(t),
            'metrics': metrics,
            'plots': plots
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/compare', methods=['POST'])
def compare():
    """API endpoint para comparar RK4 vs AB2"""
    try:
        data = request.json
        eq_name = data.get('equation', 'first_order')
        h = float(data.get('h', 0.1))
        mu = float(data.get('mu', 1.0))
        
        # Obtener ecuación
        eq_info = EQUATIONS.get(eq_name)
        if not eq_info:
            return jsonify({'success': False, 'error': 'Ecuación no encontrada'})
        
        # Función diferencial
        if 'parameter' in eq_info:
            f = get_equation(eq_name, mu=mu)
        else:
            f = get_equation(eq_name)
        
        t_span = eq_info['t_span']
        y0 = eq_info['initial_conditions']
        
        # Resolver con ambos métodos
        start = time.time()
        t_rk4, y_rk4, _ = solve_ode('RK4', f, t_span, y0, h)
        time_rk4 = (time.time() - start) * 1000
        
        start = time.time()
        t_ab2, y_ab2, _ = solve_ode('AB2', f, t_span, y0, h)
        time_ab2 = (time.time() - start) * 1000
        
        # Calcular errores
        metrics_rk4 = None
        metrics_ab2 = None
        
        if eq_info['has_analytical']:
            if 'parameter' in eq_info:
                y_true_rk4 = get_analytical_solution(eq_name, t_rk4, mu=mu)
                y_true_ab2 = get_analytical_solution(eq_name, t_ab2, mu=mu)
            else:
                y_true_rk4 = get_analytical_solution(eq_name, t_rk4)
                y_true_ab2 = get_analytical_solution(eq_name, t_ab2)
            
            if y_true_rk4 is not None:
                metrics_rk4 = calculate_error_metrics(y_rk4, y_true_rk4)
            if y_true_ab2 is not None:
                metrics_ab2 = calculate_error_metrics(y_ab2, y_true_ab2)
        
        # Generar gráficos de comparación
        plots = generate_comparison_plots(t_rk4, y_rk4, t_ab2, y_ab2, eq_name, eq_info, mu)
        
        return jsonify({
            'success': True,
            'rk4': {'time': time_rk4, 'metrics': metrics_rk4},
            'ab2': {'time': time_ab2, 'metrics': metrics_ab2},
            'plots': plots
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

def generate_plots(t, y, eq_name, eq_info, method, mu):
    """Genera gráficos para visualización"""
    plots = {}
    
    # Gráfico de solución
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if y.ndim == 1:
        ax.plot(t, y, 'b-', linewidth=2, label=f'{method} numérico')
        ax.set_ylabel('y(t)', fontsize=12)
    else:
        ax.plot(t, y[:, 0], 'b-', linewidth=2, label=f'{method} numérico')
        ax.set_ylabel('x(t)', fontsize=12)
    
    # Solución analítica si existe
    if eq_info['has_analytical']:
        if 'parameter' in eq_info:
            y_true = get_analytical_solution(eq_name, t, mu=mu)
        else:
            y_true = get_analytical_solution(eq_name, t)
        
        if y_true is not None:
            if y_true.ndim == 1:
                ax.plot(t, y_true, 'r--', linewidth=2, alpha=0.7, label='Analítica')
            else:
                ax.plot(t, y_true[:, 0], 'r--', linewidth=2, alpha=0.7, label='Analítica')
    
    ax.set_xlabel('t', fontsize=12)
    ax.set_title(f'{eq_info["name"]} - Método {method}', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plots['solution'] = fig_to_base64(fig)
    plt.close(fig)
    
    # Gráfico de error
    if eq_info['has_analytical']:
        if 'parameter' in eq_info:
            y_true = get_analytical_solution(eq_name, t, mu=mu)
        else:
            y_true = get_analytical_solution(eq_name, t)
        
        if y_true is not None:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            if y.ndim == 1:
                error = np.abs(y - y_true)
            else:
                error = np.linalg.norm(y - y_true, axis=1)
            
            ax.semilogy(t, error, 'r-', linewidth=2)
            ax.set_xlabel('t', fontsize=12)
            ax.set_ylabel('Error absoluto', fontsize=12)
            ax.set_title(f'Error vs Tiempo - {method}', fontsize=14)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            
            plots['error'] = fig_to_base64(fig)
            plt.close(fig)
    
    # Retrato de fase para sistemas
    if y.ndim > 1 and y.shape[1] >= 2:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(y[:, 0], y[:, 1], 'b-', linewidth=1.5, alpha=0.7)
        ax.plot(y[0, 0], y[0, 1], 'go', markersize=10, label='Inicio')
        ax.plot(y[-1, 0], y[-1, 1], 'ro', markersize=10, label='Final')
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('y', fontsize=12)
        ax.set_title('Retrato de Fase', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axis('equal')
        plt.tight_layout()
        
        plots['phase'] = fig_to_base64(fig)
        plt.close(fig)
    
    return plots

def generate_comparison_plots(t_rk4, y_rk4, t_ab2, y_ab2, eq_name, eq_info, mu):
    """Genera gráficos de comparación entre métodos"""
    plots = {}
    
    # Comparación de soluciones
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if y_rk4.ndim == 1:
        ax.plot(t_rk4, y_rk4, 'b-', linewidth=2, label='RK4')
        ax.plot(t_ab2, y_ab2, 'orange', linewidth=2, alpha=0.7, label='AB2')
    else:
        ax.plot(t_rk4, y_rk4[:, 0], 'b-', linewidth=2, label='RK4')
        ax.plot(t_ab2, y_ab2[:, 0], 'orange', linewidth=2, alpha=0.7, label='AB2')
    
    # Solución analítica
    if eq_info['has_analytical']:
        if 'parameter' in eq_info:
            y_true = get_analytical_solution(eq_name, t_rk4, mu=mu)
        else:
            y_true = get_analytical_solution(eq_name, t_rk4)
        
        if y_true is not None:
            if y_true.ndim == 1:
                ax.plot(t_rk4, y_true, 'r--', linewidth=2, alpha=0.5, label='Analítica')
            else:
                ax.plot(t_rk4, y_true[:, 0], 'r--', linewidth=2, alpha=0.5, label='Analítica')
    
    ax.set_xlabel('t', fontsize=12)
    ax.set_ylabel('y(t)', fontsize=12)
    ax.set_title(f'Comparación RK4 vs AB2 - {eq_info["name"]}', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plots['comparison'] = fig_to_base64(fig)
    plt.close(fig)
    
    # Comparación de errores
    if eq_info['has_analytical']:
        if 'parameter' in eq_info:
            y_true_rk4 = get_analytical_solution(eq_name, t_rk4, mu=mu)
            y_true_ab2 = get_analytical_solution(eq_name, t_ab2, mu=mu)
        else:
            y_true_rk4 = get_analytical_solution(eq_name, t_rk4)
            y_true_ab2 = get_analytical_solution(eq_name, t_ab2)
        
        if y_true_rk4 is not None and y_true_ab2 is not None:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            if y_rk4.ndim == 1:
                error_rk4 = np.abs(y_rk4 - y_true_rk4)
                error_ab2 = np.abs(y_ab2 - y_true_ab2)
            else:
                error_rk4 = np.linalg.norm(y_rk4 - y_true_rk4, axis=1)
                error_ab2 = np.linalg.norm(y_ab2 - y_true_ab2, axis=1)
            
            ax.semilogy(t_rk4, error_rk4, 'b-', linewidth=2, label='RK4')
            ax.semilogy(t_ab2, error_ab2, 'orange', linewidth=2, label='AB2')
            ax.set_xlabel('t', fontsize=12)
            ax.set_ylabel('Error absoluto', fontsize=12)
            ax.set_title('Comparación de Errores', fontsize=14)
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            
            plots['error_comparison'] = fig_to_base64(fig)
            plt.close(fig)
    
    return plots

def fig_to_base64(fig):
    """Convierte figura matplotlib a base64"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    return img_base64

if __name__ == '__main__':
    print("\n" + "="*70)
    print("APLICACION WEB - METODOS NUMERICOS PARA EDOs")
    print("="*70)
    print("\nIniciando servidor Flask...")
    print("Accede a la aplicacion en: http://localhost:5000")
    print("\nPresiona Ctrl+C para detener el servidor")
    print("="*70 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
