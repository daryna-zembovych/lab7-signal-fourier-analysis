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

    #Обчислення спектру сигналу 3 способами
    X_dft = dft_matrix(x) #пряме перетворення Фур'є
    X_fft = fft_recursive(x) #алгоритм Кулі-Тьюкі
    X_np = np.fft.fft(x) #ШПФ у numpy

    #Порівняння з ШПФ у numpy
    dft_match = np.allclose(X_dft, X_np)
    fft_match = np.allclose(X_fft, X_np)

    #Бенчмарк (N = 1024)
    N_bench = 1024
    x_bench = rng.normal(size = N_bench)
    time_runs = 50 #Проганяємо кожну функцію 50 разів щоб різниця в часі бкла помітною

    t0 = time.perf_counter()
    for i in range(time_runs):
        dft_matrix(x_bench)
    time_dft = ((time.perf_counter() - t0) / time_runs) * 1000 #в мілісекундах

    t0 = time.perf_counter()
    for i in range(time_runs):
        fft_recursive(x_bench)
    time_fft = ((time.perf_counter() - t0) / time_runs) * 1000 #в мілісекундах

    ratio_dft_to_fft = time_dft / time_fft

    #Дослідження похибки апроксимації від кількості гармонік
    M_val = np.arange(1, N //2 + 1)
    RMSE_val = np.zeros(M_val.size, dtype = float)

    for index, M in enumerate(M_val):
        x_rec = idft_approx(X_fft, M)
        RMSE_val[index] = np.sqrt(np.mean((x - x_rec) ** 2))

    valid_index = np.where(RMSE_val <= RMSE_max)[0]
    if valid_index.size > 0:
        M_opt = int(M_val[valid_index[0]])
    else: 
        M_opt = int(M_val[-1])

    RMSE_m1 = RMSE_val[M1 -1]
    RMSE_m2 = RMSE_val[M2 -1]
    RMSE_opt = RMSE_val[M_opt -1]

    x_m1 = idft_approx(X_fft, M1)
    x_m2 = idft_approx(X_fft, M2)
    x_m_opt = idft_approx(X_fft, M_opt)

    print(f'Збіг нашого ДПФ з ШПФ у numpy:{dft_match}')
    print(f'Збіг нашого ШПФ з ШПФ у numpy:{fft_match}')
    print(f'Час ДПФ({time_dft:.2f} мс) у {ratio_dft_to_fft:.2f} разів більший ніж час ШПФ({time_fft:.2f} мс)')
    print(f'M1 = {M1}: RMSE = {RMSE_m1:.4f} | M2 = {M2}: RMSE = {RMSE_m2:.4f} | M_opt = {M_opt}: RMSE = {RMSE_opt:.4f}')

    #Візуалізація
    mosaic = [['time', 'time'], ['spectrum', 'rmse'], ['spectrum', 'hist']]
    fig, axes = plt.subplot_mosaic(mosaic, layout = 'constrained')
    fig.suptitle('Спектральний аналіз сигналу (Биття акустичний хвиль 12 Гц і 14 Гц)', fontsize = 13, fontweight = 'bold')

    #Осцилограмa сигналів
    ax = axes['time']
    ax.scatter(t, x, s = 12, color = 'gray', alpha = 0.6, label = 'Виміри датчика (з шумом)')
    ax.plot(t, x_m1, linestyle = '--', marker = 'o', markevery = (0, 6), markersize = 5, color = 'green', linewidth = 1.5, label=f'M₁ = {M1} (RMSE = {RMSE_m1:.2f} В)')
    ax.plot(t, x_m2, linestyle='-.', marker = 's', markevery = (3, 6), markersize = 5, color='orange', linewidth=1.5, label=f'M₂ = {M2} (RMSE = {RMSE_m2:.2f} В)')
    ax.plot(t, x_m_opt, linestyle='-', color='blue', linewidth=2.0, label=f'M_opt = {M_opt} (RMSE = {RMSE_opt:.2f} В)')
    ax.set_title("Часова область: виміряний сигнал та апроксимація рядом Фур'є")
    ax.set_xlabel('Час t, с')
    ax.set_ylabel('Амплітуда сигналу x, В')
    ax.legend(loc='upper right', ncol=2, frameon=True)

    #Амплітудний спектр сигналу [0, fs / 2]
    ax = axes['spectrum']
    half_N = N // 2
    freqs = np.arange(half_N + 1) * (fs / N)
    amps = np.abs(X_fft[:half_N + 1]) * (2.0 / N)
    amps[0] = np.abs(X_fft[0]) / N
    amps[-1] = np.abs(X_fft[half_N]) / N

    ax.bar(freqs, amps, width=0.8, color='teal', edgecolor='black', linewidth=0.5)
    ax.set_xlim(0, fs / 2)
    ax.set_ylim(0, max(amps) * 1.25)
    ax.set_title(f'Амплітудний спектр сигналу (0–{int(fs // 2)} Гц)')
    ax.set_xlabel('Частота f, Гц')
    ax.set_ylabel('Амплітуда A, В')

    peak_index = int(np.argmax(amps))
    ax.annotate(f'Піки биття: f1 = 12 Гц, f2 = 14 Гц\n(A ≈ {amps[peak_index]:.2f} В)',
        xy=(freqs[peak_index], amps[peak_index]), xytext=(freqs[peak_index] + 18, amps[peak_index] * 0.92),
        arrowprops=dict(arrowstyle='->', color='black', lw=1.2), fontweight='bold')

    info_text = (f'Верифікація та швидкодія (N = {N_bench}):\n'
        f'• Збіг ДПФ з np.fft.fft: {dft_match}\n'
        f'• Збіг ШПФ з np.fft.fft: {fft_match}\n'
        f'• Час ДПФ: {time_dft:.1f} мс | ШПФ: {time_fft:.1f} мс\n'
        f'• Прискорення ШПФ: {ratio_dft_to_fft:.1f}×')
    ax.text(0.35, 0.4, info_text, transform=ax.transAxes, fontsize=9, bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='lightgray', alpha=0.9))

    #Залежність RMSE від кількості гармонік M
    ax = axes['rmse']
    ax.plot(M_val, RMSE_val, color='blue', linewidth=1.8, label='RMSE(M)')
    ax.axhline(RMSE_max, color='red', linestyle='--', linewidth=1.3, label=f'Поріг ({RMSE_max:.2f} В)')
    ax.scatter([M_opt], [RMSE_opt], color='orange', zorder=5, s=45)
    ax.set_yscale('log')
    ax.set_title('Похибка апроксимації залежно від кількості гармонік')
    ax.set_xlabel('Кількість гармонік M')
    ax.set_ylabel('RMSE, В (log)')
    ax.annotate(f'M_opt = {M_opt}\n(RMSE = {RMSE_opt:.4f} В)', xy=(M_opt, RMSE_opt),
                xytext=(M_opt + 15, RMSE_opt * 0.0001), arrowprops=dict(arrowstyle='->', color='red', lw=1.2), color='red',
                fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='#ffe6e6', edgecolor='red'))
    ax.legend(loc='lower left')

    #Гістограма залишків при M_opt
    ax = axes['hist']
    residuals = x - x_m_opt
    mu_res = np.mean(residuals)
    std_res = np.std(residuals)

    ax.hist(residuals, bins=18, density=True, color='#4fc3f7', edgecolor='white', label='Залишки e')
    x_norm = np.linspace(residuals.min() - 0.1, residuals.max() + 0.1, 200)
    pdf_norm = (1.0 / (std_res * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_norm - mu_res) / std_res) ** 2)
    ax.plot(x_norm, pdf_norm, color='red', linewidth=2.0, label=f'N({mu_res:.2f}, {std_res:.2f}^2)')
    ax.set_title(f'Розподіл залишків при M_opt = {M_opt}')
    ax.set_xlabel('Залишок e, В')
    ax.set_ylabel('Щільність')
    ax.legend(loc='upper right')
    
    #Збереження графіків
    fig.savefig('fourier_analysis_report.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    main()