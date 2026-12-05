import time
import numpy as np
import matplotlib.pyplot as plt

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    N = X.size
    X_trunc = np.zeros_like(X, dtype=np.complex128)

    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1]
    X_trunc[-M:] = X[-M:]

    n = np.arange(N)
    k = n.reshape((N, 1))
    W_inv = np.exp(2j * np.pi * n * k / N) / N
    x_rec = W_inv @ X_trunc
    return np.real(x_rec)

def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    N = x.size
    if N <=1:
        return x.astype(np.complex128)

    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N//2) / N) * odd
    return np.concatenate([even + factor, even - factor])

def main():
    '''Точка входу програми'''
    #Початкові дані:
    var = 7
    N = 256
    T = 1.0
    fs = N / T
    sigma = 0.2
    M1, M2 = 12, 13
    RMSE_max = 0.22

    t = np.linspace(0, T, N, endpoint=False) #Сітка часу
    x_clear = 2 * np.sin(2*np.pi*12*t) + 2*np.sin(2*np.pi*14*t) #Чистий(ідеальний) сигнал

    rng = np.random.default_rng(seed = var)
    noise = rng.normal(loc = 0, scale = sigma, size = N)
    x = x_clear + noise # Реальний виміряний сигнал

    #Збереження даних у csv файл
    data = np.column_stack((t, x, x_clear))
    np.savetxt('signal_data.csv', data, delimiter =',', header='t, x. x_clear')

    #Перевірка зчитування
    loaded = np.loadtxt('signal_data.csv', delimiter=',', skiprows = 1)
    t = loaded[:, 0]
    x = loaded[:, 1]
    
    for t_i, x_i in zip(t, x):
        print(round(t_i, 3), round(x_i, 3))

if __name__ == '__main__':
    main()