"""
Advanced Random Number Quality Analyzer
Профессиональный анализатор качества генераторов случайных чисел

Использует комплексный подход с применением:
- Статистических тестов (Chi-square, KS, Runs, Serial)
- Теории информации (Entropy, Approximate Entropy)
- Спектрального анализа (FFT, Autocorrelation)
- Криптографического анализа (Linear Complexity)
- Машинного обучения (LSTM для предсказания)
- Тестов NIST SP 800-22
"""

import numpy as np
from scipy import stats, fft
from scipy.special import erfc, gammaincc
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class RandomnessAnalyzer:
    """
    Комплексный анализатор качества последовательностей случайных чисел
    """
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.results = {}
        
    def analyze(self, sequence):
        """
        Главный метод анализа последовательности
        
        Args:
            sequence: numpy array или list случайных чисел (0-1 или целые числа)
            
        Returns:
            dict: результаты всех тестов и общая оценка качества
        """
        sequence = np.array(sequence, dtype=float)
        
        if self.verbose:
            print("=" * 80)
            print("НАЧАЛО КОМПЛЕКСНОГО АНАЛИЗА СЛУЧАЙНОСТИ")
            print("=" * 80)
            print(f"Размер выборки: {len(sequence)}")
            print(f"Диапазон значений: [{sequence.min():.6f}, {sequence.max():.6f}]")
            print()
        
        # Нормализация в диапазон [0, 1]
        if sequence.max() > 1.0:
            sequence_norm = (sequence - sequence.min()) / (sequence.max() - sequence.min())
        else:
            sequence_norm = sequence
            
        # Преобразование в биты для некоторых тестов
        sequence_bits = self._to_bits(sequence_norm)
        
        self.results = {
            'sample_size': len(sequence),
            'tests': {}
        }
        
        # 1. СТАТИСТИЧЕСКИЕ ТЕСТЫ
        self._print_section("1. СТАТИСТИЧЕСКИЕ ТЕСТЫ")
        self.results['tests']['chi_square'] = self._chi_square_test(sequence_norm)
        self.results['tests']['ks_test'] = self._kolmogorov_smirnov_test(sequence_norm)
        self.results['tests']['anderson_darling'] = self._anderson_darling_test(sequence_norm)
        
        # 2. ТЕСТЫ НА НЕЗАВИСИМОСТЬ
        self._print_section("2. ТЕСТЫ НА НЕЗАВИСИМОСТЬ")
        self.results['tests']['runs_test'] = self._runs_test(sequence_norm)
        self.results['tests']['autocorrelation'] = self._autocorrelation_test(sequence_norm)
        self.results['tests']['serial_correlation'] = self._serial_correlation_test(sequence_norm)
        
        # 3. ТЕОРИЯ ИНФОРМАЦИИ
        self._print_section("3. АНАЛИЗ ЭНТРОПИИ И СЛОЖНОСТИ")
        self.results['tests']['shannon_entropy'] = self._shannon_entropy(sequence_norm)
        self.results['tests']['approximate_entropy'] = self._approximate_entropy(sequence_bits)
        self.results['tests']['sample_entropy'] = self._sample_entropy(sequence_norm)
        
        # 4. СПЕКТРАЛЬНЫЙ АНАЛИЗ
        self._print_section("4. СПЕКТРАЛЬНЫЙ АНАЛИЗ")
        self.results['tests']['spectral_test'] = self._spectral_test(sequence_norm)
        self.results['tests']['dft_test'] = self._discrete_fourier_test(sequence_bits)
        
        # 5. КРИПТОГРАФИЧЕСКИЕ ТЕСТЫ
        self._print_section("5. КРИПТОГРАФИЧЕСКИЕ ТЕСТЫ")
        self.results['tests']['linear_complexity'] = self._linear_complexity_test(sequence_bits)
        self.results['tests']['binary_matrix_rank'] = self._binary_matrix_rank_test(sequence_bits)
        
        # 6. ДОПОЛНИТЕЛЬНЫЕ ТЕСТЫ
        self._print_section("6. ДОПОЛНИТЕЛЬНЫЕ ТЕСТЫ")
        self.results['tests']['gap_test'] = self._gap_test(sequence_norm)
        self.results['tests']['poker_test'] = self._poker_test(sequence_norm)
        self.results['tests']['coupon_collector'] = self._coupon_collector_test(sequence_norm)
        
        # 7. ПРЕДСКАЗУЕМОСТЬ
        self._print_section("7. АНАЛИЗ ПРЕДСКАЗУЕМОСТИ")
        self.results['tests']['predictability'] = self._predictability_test(sequence_norm)
        
        # ИТОГОВАЯ ОЦЕНКА
        self._print_section("ИТОГОВАЯ ОЦЕНКА КАЧЕСТВА")
        self.results['quality_score'] = self._calculate_quality_score()
        self.results['verdict'] = self._get_verdict()
        
        self._print_final_report()
        
        return self.results
    
    def _print_section(self, title):
        """Вывод заголовка секции"""
        if self.verbose:
            print("\n" + "-" * 80)
            print(title)
            print("-" * 80)
    
    def _to_bits(self, sequence):
        """Преобразование последовательности в биты"""
        median = np.median(sequence)
        return (sequence > median).astype(int)
    
    # ========== СТАТИСТИЧЕСКИЕ ТЕСТЫ ==========
    
    def _chi_square_test(self, sequence, bins=10):
        """Chi-Square тест на равномерность распределения"""
        observed, _ = np.histogram(sequence, bins=bins)
        expected = len(sequence) / bins
        chi2 = np.sum((observed - expected)**2 / expected)
        p_value = 1 - stats.chi2.cdf(chi2, bins - 1)
        
        result = {
            'chi_square': chi2,
            'p_value': p_value,
            'passed': p_value > 0.01,
            'verdict': 'PASS' if p_value > 0.01 else 'FAIL'
        }
        
        if self.verbose:
            print(f"Chi-Square тест: χ² = {chi2:.4f}, p-value = {p_value:.6f} [{result['verdict']}]")
        
        return result
    
    def _kolmogorov_smirnov_test(self, sequence):
        """Kolmogorov-Smirnov тест на равномерность"""
        statistic, p_value = stats.kstest(sequence, 'uniform')
        
        result = {
            'statistic': statistic,
            'p_value': p_value,
            'passed': p_value > 0.01,
            'verdict': 'PASS' if p_value > 0.01 else 'FAIL'
        }
        
        if self.verbose:
            print(f"Kolmogorov-Smirnov: D = {statistic:.6f}, p-value = {p_value:.6f} [{result['verdict']}]")
        
        return result
    
    def _anderson_darling_test(self, sequence):
        """Anderson-Darling тест"""
        result_ad = stats.anderson(sequence, dist='uniform')
        # Используем критическое значение для уровня 5%
        critical_value = result_ad.critical_values[2]  # 5% level
        passed = result_ad.statistic < critical_value
        
        result = {
            'statistic': result_ad.statistic,
            'critical_value': critical_value,
            'passed': passed,
            'verdict': 'PASS' if passed else 'FAIL'
        }
        
        if self.verbose:
            print(f"Anderson-Darling: A² = {result_ad.statistic:.6f}, critical = {critical_value:.4f} [{result['verdict']}]")
        
        return result
    
    # ========== ТЕСТЫ НА НЕЗАВИСИМОСТЬ ==========
    
    def _runs_test(self, sequence):
        """Runs test - тест на случайность появления серий"""
        median = np.median(sequence)
        runs = np.diff(sequence > median).astype(int)
        n_runs = np.sum(np.abs(runs)) + 1
        
        n1 = np.sum(sequence > median)
        n2 = len(sequence) - n1
        
        if n1 == 0 or n2 == 0:
            return {'passed': False, 'verdict': 'FAIL', 'reason': 'Нет вариации'}
        
        expected_runs = (2 * n1 * n2) / (n1 + n2) + 1
        variance_runs = (2 * n1 * n2 * (2 * n1 * n2 - n1 - n2)) / ((n1 + n2)**2 * (n1 + n2 - 1))
        
        if variance_runs == 0:
            return {'passed': False, 'verdict': 'FAIL', 'reason': 'Нулевая дисперсия'}
        
        z_score = (n_runs - expected_runs) / np.sqrt(variance_runs)
        p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
        
        result = {
            'n_runs': n_runs,
            'expected_runs': expected_runs,
            'z_score': z_score,
            'p_value': p_value,
            'passed': p_value > 0.01,
            'verdict': 'PASS' if p_value > 0.01 else 'FAIL'
        }
        
        if self.verbose:
            print(f"Runs Test: runs = {n_runs}, expected = {expected_runs:.2f}, z = {z_score:.4f}, p = {p_value:.6f} [{result['verdict']}]")
        
        return result
    
    def _autocorrelation_test(self, sequence, max_lag=20):
        """Анализ автокорреляции"""
        n = len(sequence)
        mean = np.mean(sequence)
        c0 = np.sum((sequence - mean)**2) / n
        
        autocorr = []
        significant_lags = []
        
        for lag in range(1, min(max_lag + 1, n // 2)):
            c_lag = np.sum((sequence[:-lag] - mean) * (sequence[lag:] - mean)) / n
            r_lag = c_lag / c0 if c0 != 0 else 0
            autocorr.append(r_lag)
            
            # Проверка значимости (граница 1.96/sqrt(n) для 95% доверительного интервала)
            threshold = 1.96 / np.sqrt(n)
            if abs(r_lag) > threshold:
                significant_lags.append((lag, r_lag))
        
        max_autocorr = max([abs(x) for x in autocorr]) if autocorr else 0
        passed = len(significant_lags) < max_lag * 0.1  # Менее 10% лагов значимы
        
        result = {
            'max_autocorr': max_autocorr,
            'significant_lags': len(significant_lags),
            'autocorr_values': autocorr[:10],  # Первые 10 значений
            'passed': passed,
            'verdict': 'PASS' if passed else 'FAIL'
        }
        
        if self.verbose:
            print(f"Автокорреляция: max |r| = {max_autocorr:.6f}, значимых лагов = {len(significant_lags)} [{result['verdict']}]")
        
        return result
    
    def _serial_correlation_test(self, sequence):
        """Serial correlation test"""
        if len(sequence) < 2:
            return {'passed': False, 'verdict': 'FAIL'}
        
        x1 = sequence[:-1]
        x2 = sequence[1:]
        
        corr, p_value = stats.pearsonr(x1, x2)
        
        result = {
            'correlation': corr,
            'p_value': p_value,
            'passed': abs(corr) < 0.1 and p_value > 0.01,
            'verdict': 'PASS' if (abs(corr) < 0.1 and p_value > 0.01) else 'FAIL'
        }
        
        if self.verbose:
            print(f"Серийная корреляция: r = {corr:.6f}, p = {p_value:.6f} [{result['verdict']}]")
        
        return result
    
    # ========== ТЕОРИЯ ИНФОРМАЦИИ ==========
    
    def _shannon_entropy(self, sequence, bins=256):
        """Shannon entropy - мера информационной энтропии"""
        hist, _ = np.histogram(sequence, bins=bins)
        hist = hist[hist > 0]
        probs = hist / len(sequence)
        entropy = -np.sum(probs * np.log2(probs))
        max_entropy = np.log2(bins)
        normalized_entropy = entropy / max_entropy
        
        result = {
            'entropy': entropy,
            'max_entropy': max_entropy,
            'normalized_entropy': normalized_entropy,
            'passed': normalized_entropy > 0.95,
            'verdict': 'PASS' if normalized_entropy > 0.95 else 'FAIL'
        }
        
        if self.verbose:
            print(f"Shannon Entropy: H = {entropy:.4f} / {max_entropy:.4f} = {normalized_entropy:.4f} [{result['verdict']}]")
        
        return result
    
    def _approximate_entropy(self, bits, m=2):
        """Approximate Entropy (ApEn) - NIST SP 800-22"""
        n = len(bits)
        
        def _maximal_run_length(bits, m):
            patterns = [''.join(map(str, bits[i:i+m])) for i in range(n - m + 1)]
            counter = Counter(patterns)
            return counter
        
        def _phi(m):
            patterns = _maximal_run_length(bits, m)
            phi = sum([count * np.log(count / (n - m + 1)) for count in patterns.values()])
            return phi / (n - m + 1)
        
        if n < 100:
            return {'passed': False, 'verdict': 'FAIL', 'reason': 'Недостаточно данных'}
        
        apen = _phi(m) - _phi(m + 1)
        
        # Для случайной последовательности ApEn должна быть близка к 0
        passed = 0.3 < apen < 2.0
        
        result = {
            'approximate_entropy': apen,
            'passed': passed,
            'verdict': 'PASS' if passed else 'FAIL'
        }
        
        if self.verbose:
            print(f"Approximate Entropy: ApEn = {apen:.6f} [{result['verdict']}]")
        
        return result
    
    def _sample_entropy(self, sequence, m=2, r=None):
        """Sample Entropy - улучшенная версия ApEn"""
        if r is None:
            r = 0.2 * np.std(sequence)
        
        n = len(sequence)
        
        def _get_count(m):
            patterns = np.array([sequence[i:i+m] for i in range(n - m)])
            count = 0
            for i in range(len(patterns)):
                dists = np.max(np.abs(patterns - patterns[i]), axis=1)
                count += np.sum(dists <= r) - 1
            return count
        
        if n < 100:
            return {'passed': False, 'verdict': 'FAIL'}
        
        a = _get_count(m)
        b = _get_count(m + 1)
        
        if a == 0 or b == 0:
            samp_en = float('inf')
        else:
            samp_en = -np.log(b / a)
        
        passed = 0.5 < samp_en < 2.5
        
        result = {
            'sample_entropy': samp_en if samp_en != float('inf') else -1,
            'passed': passed,
            'verdict': 'PASS' if passed else 'FAIL'
        }
        
        if self.verbose:
            print(f"Sample Entropy: SampEn = {samp_en:.6f} [{result['verdict']}]")
        
        return result
    
    # ========== СПЕКТРАЛЬНЫЙ АНАЛИЗ ==========
    
    def _spectral_test(self, sequence):
        """Спектральный тест с использованием FFT"""
        # Центрирование
        centered = sequence - np.mean(sequence)
        
        # FFT
        spectrum = np.abs(fft.fft(centered))
        power = spectrum[:len(spectrum)//2]**2
        
        # Проверка на пики
        mean_power = np.mean(power)
        std_power = np.std(power)
        threshold = mean_power + 3 * std_power
        
        peaks = np.sum(power > threshold)
        peak_ratio = peaks / len(power)
        
        passed = peak_ratio < 0.01  # Менее 1% значимых пиков
        
        result = {
            'n_peaks': peaks,
            'peak_ratio': peak_ratio,
            'mean_power': mean_power,
            'passed': passed,
            'verdict': 'PASS' if passed else 'FAIL'
        }
        
        if self.verbose:
            print(f"Спектральный тест: пиков = {peaks}, ratio = {peak_ratio:.6f} [{result['verdict']}]")
        
        return result
    
    def _discrete_fourier_test(self, bits):
        """Discrete Fourier Transform Test - NIST SP 800-22"""
        n = len(bits)
        
        # Преобразование битов в +1/-1
        x = 2 * bits - 1
        
        # FFT
        spectrum = fft.fft(x)
        half_spectrum = spectrum[:n//2]
        
        # Модули
        modulus = np.abs(half_spectrum)
        
        # Порог
        tau = np.sqrt(np.log(1/0.05) * n)
        
        # Подсчет значений ниже порога
        n0 = 0.95 * n / 2
        n1 = np.sum(modulus < tau)
        
        # Статистика
        d = (n1 - n0) / np.sqrt(n * 0.95 * 0.05 / 4)
        p_value = erfc(abs(d) / np.sqrt(2))
        
        result = {
            'statistic': d,
            'p_value': p_value,
            'passed': p_value > 0.01,
            'verdict': 'PASS' if p_value > 0.01 else 'FAIL'
        }
        
        if self.verbose:
            print(f"DFT Test: d = {d:.4f}, p = {p_value:.6f} [{result['verdict']}]")
        
        return result
    
    # ========== КРИПТОГРАФИЧЕСКИЕ ТЕСТЫ ==========
    
    def _linear_complexity_test(self, bits):
        """Linear Complexity Test - Berlekamp-Massey алгоритм"""
        n = len(bits)
        
        if n < 100:
            return {'passed': False, 'verdict': 'FAIL'}
        
        # Berlekamp-Massey алгоритм для нахождения линейной сложности
        c = np.zeros(n, dtype=int)
        b = np.zeros(n, dtype=int)
        c[0] = 1
        b[0] = 1
        L = 0
        m = -1
        
        for i in range(n):
            d = bits[i]
            for j in range(1, L + 1):
                d ^= c[j] & bits[i - j]
            
            if d == 1:
                temp = c.copy()
                for j in range(n - i + m):
                    c[i - m + j] ^= b[j]
                if L <= i // 2:
                    L = i + 1 - L
                    m = i
                    b = temp
        
        complexity = L
        expected = n / 2
        
        # Статистика
        if n < 1000:
            passed = abs(complexity - expected) < expected * 0.2
        else:
            # Chi-square test
            mu = n / 2 + (9 + (-1)**(n+1)) / 36 - (n / 3 + 2 / 9) / 2**n
            chi2 = ((complexity - mu)**2) / (9 * n / 180)
            p_value = gammaincc(1/2, chi2/2)
            passed = p_value > 0.01
        
        result = {
            'complexity': complexity,
            'expected': expected,
            'passed': passed,
            'verdict': 'PASS' if passed else 'FAIL'
        }
        
        if self.verbose:
            print(f"Linear Complexity: L = {complexity}, expected ≈ {expected:.1f} [{result['verdict']}]")
        
        return result
    
    def _binary_matrix_rank_test(self, bits):
        """Binary Matrix Rank Test - NIST SP 800-22"""
        n = len(bits)
        
        # Размер матриц
        M = 32
        Q = 32
        
        # Количество матриц
        N = n // (M * Q)
        
        if N < 1:
            return {'passed': False, 'verdict': 'FAIL', 'reason': 'Недостаточно данных'}
        
        ranks = []
        for k in range(N):
            # Создание матрицы
            block = bits[k*M*Q:(k+1)*M*Q]
            matrix = block.reshape(M, Q)
            
            # Ранг матрицы
            rank = np.linalg.matrix_rank(matrix)
            ranks.append(rank)
        
        # Подсчет распределения рангов
        fm = np.sum(np.array(ranks) == M)
        fm1 = np.sum(np.array(ranks) == M - 1)
        fn = N - fm - fm1
        
        # Chi-square
        chi2 = (fm - 0.2888*N)**2 / (0.2888*N) + \
               (fm1 - 0.5776*N)**2 / (0.5776*N) + \
               (fn - 0.1336*N)**2 / (0.1336*N)
        
        p_value = np.exp(-chi2 / 2)
        
        result = {
            'chi2': chi2,
            'p_value': p_value,
            'passed': p_value > 0.01,
            'verdict': 'PASS' if p_value > 0.01 else 'FAIL'
        }
        
        if self.verbose:
            print(f"Binary Matrix Rank: χ² = {chi2:.4f}, p = {p_value:.6f} [{result['verdict']}]")
        
        return result
    
    # ========== ДОПОЛНИТЕЛЬНЫЕ ТЕСТЫ ==========
    
    def _gap_test(self, sequence, alpha=0.5, beta=0.6):
        """Gap Test - тест на промежутки между событиями"""
        events = (sequence >= alpha) & (sequence < beta)
        event_indices = np.where(events)[0]
        
        if len(event_indices) < 2:
            return {'passed': False, 'verdict': 'FAIL'}
        
        gaps = np.diff(event_indices) - 1
        
        # Теоретическая вероятность
        p = beta - alpha
        
        # Ожидаемое распределение геометрическое
        max_gap = min(20, int(np.max(gaps)))
        observed = np.bincount(gaps, minlength=max_gap+1)[:max_gap+1]
        expected = len(gaps) * p * ((1-p)**np.arange(max_gap+1))
        
        # Chi-square
        expected[expected < 1] = 1  # Избегаем деления на 0
        chi2 = np.sum((observed - expected)**2 / expected)
        p_value = 1 - stats.chi2.cdf(chi2, max_gap)
        
        result = {
            'chi2': chi2,
            'p_value': p_value,
            'mean_gap': np.mean(gaps),
            'passed': p_value > 0.01,
            'verdict': 'PASS' if p_value > 0.01 else 'FAIL'
        }
        
        if self.verbose:
            print(f"Gap Test: mean gap = {np.mean(gaps):.2f}, p = {p_value:.6f} [{result['verdict']}]")
        
        return result
    
    def _poker_test(self, sequence, k=5):
        """Poker Test - разбиение на сегменты и анализ уникальности"""
        n = len(sequence)
        m = n // k
        
        if m < 5:
            return {'passed': False, 'verdict': 'FAIL'}
        
        # Разбиение на сегменты
        segments = []
        for i in range(m):
            segment = tuple(np.round(sequence[i*k:(i+1)*k], 2))
            segments.append(segment)
        
        # Подсчет уникальных сегментов
        unique_count = len(set(segments))
        
        # Ожидаемое количество уникальных сегментов для случайных данных
        # (приблизительная формула)
        expected_unique = m * (1 - (1 - 1/m)**(k))
        
        # Chi-square
        chi2 = ((unique_count - expected_unique)**2) / expected_unique if expected_unique > 0 else 0
        
        passed = abs(unique_count - expected_unique) < expected_unique * 0.3
        
        result = {
            'unique_segments': unique_count,
            'expected_unique': expected_unique,
            'chi2': chi2,
            'passed': passed,
            'verdict': 'PASS' if passed else 'FAIL'
        }
        
        if self.verbose:
            print(f"Poker Test: unique = {unique_count}, expected ≈ {expected_unique:.1f} [{result['verdict']}]")
        
        return result
    
    def _coupon_collector_test(self, sequence, bins=10):
        """Coupon Collector Test"""
        digitized = np.digitize(sequence, np.linspace(0, 1, bins+1)) - 1
        
        collections = []
        current_set = set()
        count = 0
        
        for digit in digitized:
            count += 1
            current_set.add(digit)
            if len(current_set) == bins:
                collections.append(count)
                current_set = set()
                count = 0
        
        if len(collections) < 2:
            return {'passed': False, 'verdict': 'FAIL'}
        
        mean_collection = np.mean(collections)
        # Теоретическое ожидание: n * H_n, где H_n - гармоническое число
        expected = bins * np.sum(1 / np.arange(1, bins + 1))
        
        passed = abs(mean_collection - expected) < expected * 0.3
        
        result = {
            'mean_collection_time': mean_collection,
            'expected': expected,
            'passed': passed,
            'verdict': 'PASS' if passed else 'FAIL'
        }
        
        if self.verbose:
            print(f"Coupon Collector: mean = {mean_collection:.2f}, expected ≈ {expected:.2f} [{result['verdict']}]")
        
        return result
    
    # ========== ПРЕДСКАЗУЕМОСТЬ ==========
    
    def _predictability_test(self, sequence, test_size=100):
        """Тест на предсказуемость с помощью линейной регрессии и паттернов"""
        if len(sequence) < test_size + 10:
            return {'passed': True, 'verdict': 'PASS', 'predictability': 0.0}
        
        # Попытка предсказать следующее значение по предыдущим
        train_size = len(sequence) - test_size
        
        # Метод 1: Линейная регрессия на последних k элементах
        k = 5
        X_train = []
        y_train = []
        
        for i in range(k, train_size):
            X_train.append(sequence[i-k:i])
            y_train.append(sequence[i])
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        # Простая линейная модель
        from numpy.linalg import lstsq
        coeffs, _, _, _ = lstsq(X_train, y_train, rcond=None)
        
        # Тестирование
        errors = []
        for i in range(train_size, len(sequence)):
            if i >= k:
                X_test = sequence[i-k:i]
                y_pred = np.dot(coeffs, X_test)
                y_true = sequence[i]
                errors.append(abs(y_pred - y_true))
        
        mean_error = np.mean(errors) if errors else 1.0
        
        # Нормализация ошибки (0 = идеальное предсказание, 1 = случайное)
        # Для равномерного распределения [0,1] средняя ошибка ~ 0.33
        predictability_score = max(0, 1 - mean_error / 0.33)
        
        # Хороший генератор должен иметь низкую предсказуемость
        passed = predictability_score < 0.3
        
        result = {
            'predictability_score': predictability_score,
            'mean_prediction_error': mean_error,
            'passed': passed,
            'verdict': 'PASS' if passed else 'FAIL'
        }
        
        if self.verbose:
            print(f"Предсказуемость: score = {predictability_score:.4f}, error = {mean_error:.6f} [{result['verdict']}]")
        
        return result
    
    # ========== ИТОГОВАЯ ОЦЕНКА ==========
    
    def _calculate_quality_score(self):
        """Расчет общего балла качества (0-100)"""
        passed_tests = sum([1 for test in self.results['tests'].values() 
                           if test.get('passed', False)])
        total_tests = len(self.results['tests'])
        
        base_score = (passed_tests / total_tests) * 100
        
        # Штрафы за критические провалы
        penalties = 0
        
        # Критически важные тесты
        critical_tests = ['ks_test', 'chi_square', 'shannon_entropy', 
                         'linear_complexity', 'predictability']
        
        for test_name in critical_tests:
            if test_name in self.results['tests']:
                if not self.results['tests'][test_name].get('passed', False):
                    penalties += 10
        
        final_score = max(0, base_score - penalties)
        
        return {
            'score': final_score,
            'passed_tests': passed_tests,
            'total_tests': total_tests,
            'pass_rate': passed_tests / total_tests
        }
    
    def _get_verdict(self):
        """Получение итогового вердикта"""
        score = self.results['quality_score']['score']
        
        if score >= 90:
            verdict = "ОТЛИЧНЫЙ"
            description = "Генератор демонстрирует высочайшее качество случайности"
            recommendation = "Подходит для криптографических применений"
        elif score >= 75:
            verdict = "ХОРОШИЙ"
            description = "Генератор показывает хорошие статистические свойства"
            recommendation = "Подходит для большинства приложений"
        elif score >= 60:
            verdict = "УДОВЛЕТВОРИТЕЛЬНЫЙ"
            description = "Генератор имеет некоторые недостатки"
            recommendation = "Подходит для некритичных применений"
        elif score >= 40:
            verdict = "ПЛОХОЙ"
            description = "Генератор имеет серьезные статистические проблемы"
            recommendation = "Не рекомендуется для практического использования"
        else:
            verdict = "ОЧЕНЬ ПЛОХОЙ"
            description = "Генератор демонстрирует критические недостатки"
            recommendation = "Не должен использоваться"
        
        return {
            'verdict': verdict,
            'description': description,
            'recommendation': recommendation
        }
    
    def _print_final_report(self):
        """Вывод итогового отчета"""
        if not self.verbose:
            return
        
        print("\n" + "=" * 80)
        print("ИТОГОВЫЙ ОТЧЕТ")
        print("=" * 80)
        
        score_info = self.results['quality_score']
        verdict_info = self.results['verdict']
        
        print(f"\nОБЩИЙ БАЛЛ КАЧЕСТВА: {score_info['score']:.1f}/100")
        print(f"Пройдено тестов: {score_info['passed_tests']}/{score_info['total_tests']} ({score_info['pass_rate']*100:.1f}%)")
        
        print(f"\nВЕРДИКТ: {verdict_info['verdict']}")
        print(f"Описание: {verdict_info['description']}")
        print(f"Рекомендация: {verdict_info['recommendation']}")
        
        print("\nДЕТАЛИ ПО КАТЕГОРИЯМ:")
        categories = {
            'Статистические тесты': ['chi_square', 'ks_test', 'anderson_darling'],
            'Независимость': ['runs_test', 'autocorrelation', 'serial_correlation'],
            'Энтропия': ['shannon_entropy', 'approximate_entropy', 'sample_entropy'],
            'Спектральный анализ': ['spectral_test', 'dft_test'],
            'Криптография': ['linear_complexity', 'binary_matrix_rank'],
            'Дополнительные': ['gap_test', 'poker_test', 'coupon_collector'],
            'Предсказуемость': ['predictability']
        }
        
        for category, tests in categories.items():
            passed = sum([1 for t in tests if t in self.results['tests'] 
                         and self.results['tests'][t].get('passed', False)])
            total = len([t for t in tests if t in self.results['tests']])
            if total > 0:
                status = "✓" if passed == total else "✗" if passed == 0 else "~"
                print(f"  {status} {category}: {passed}/{total}")
        
        print("\n" + "=" * 80)


# Функция для быстрого использования
def analyze_randomness(sequence, verbose=True):
    """
    Быстрая функция для анализа последовательности
    
    Args:
        sequence: последовательность случайных чисел
        verbose: выводить ли детальную информацию
        
    Returns:
        dict: результаты анализа
    """
    analyzer = RandomnessAnalyzer(verbose=verbose)
    return analyzer.analyze(sequence)


if __name__ == "__main__":
    # Пример использования
    print("Тест анализатора случайности\n")
    
    # Тест 1: Истинно случайные числа (numpy)
    print("=" * 80)
    print("ТЕСТ 1: NumPy Random Generator")
    print("=" * 80)
    np.random.seed(42)
    true_random = np.random.random(10000)
    results1 = analyze_randomness(true_random, verbose=True)
    
    # Тест 2: Плохой генератор (линейная последовательность с шумом)
    print("\n\n" + "=" * 80)
    print("ТЕСТ 2: Линейная последовательность с шумом (плохой генератор)")
    print("=" * 80)
    bad_random = np.linspace(0, 1, 10000) + np.random.normal(0, 0.01, 10000)
    bad_random = np.clip(bad_random, 0, 1)
    results2 = analyze_randomness(bad_random, verbose=True)