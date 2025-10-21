"""
Расширенный набор тестов NIST SP 800-22
Дополнительные криптографические тесты для анализа случайности
"""

import numpy as np
from scipy.special import erfc, gammaincc, hyp1f1
from scipy.stats import chi2
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class NISTExtendedTests:
    """
    Полный набор тестов NIST SP 800-22 для криптографического анализа
    """
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        
    def run_all_tests(self, bits):
        """
        Запуск всех NIST тестов
        
        Args:
            bits: numpy array из 0 и 1
            
        Returns:
            dict: результаты всех тестов
        """
        bits = np.array(bits, dtype=int)
        n = len(bits)
        
        if self.verbose:
            print("\n" + "=" * 80)
            print("NIST SP 800-22 РАСШИРЕННЫЙ ПАКЕТ ТЕСТОВ")
            print("=" * 80)
            print(f"Размер последовательности: {n} бит")
            print()
        
        results = {}
        
        # 1. Frequency (Monobit) Test
        results['frequency_monobit'] = self.frequency_monobit_test(bits)
        
        # 2. Frequency Test within a Block
        results['frequency_block'] = self.block_frequency_test(bits)
        
        # 3. Runs Test
        results['runs'] = self.runs_test(bits)
        
        # 4. Test for the Longest Run of Ones in a Block
        results['longest_run'] = self.longest_run_test(bits)
        
        # 5. Binary Matrix Rank Test (уже есть в основном модуле)
        results['matrix_rank'] = self.binary_matrix_rank_test(bits)
        
        # 6. Discrete Fourier Transform (Spectral) Test
        results['dft_spectral'] = self.dft_test(bits)
        
        # 7. Non-overlapping Template Matching Test
        results['non_overlapping_template'] = self.non_overlapping_template_test(bits)
        
        # 8. Overlapping Template Matching Test
        results['overlapping_template'] = self.overlapping_template_test(bits)
        
        # 9. Maurer's "Universal Statistical" Test
        results['universal'] = self.universal_test(bits)
        
        # 10. Linear Complexity Test
        results['linear_complexity'] = self.linear_complexity_test(bits)
        
        # 11. Serial Test
        results['serial'] = self.serial_test(bits)
        
        # 12. Approximate Entropy Test
        results['approximate_entropy'] = self.approximate_entropy_test(bits)
        
        # 13. Cumulative Sums Test
        results['cumulative_sums_forward'] = self.cumulative_sums_test(bits, mode='forward')
        results['cumulative_sums_backward'] = self.cumulative_sums_test(bits, mode='backward')
        
        # 14. Random Excursions Test
        results['random_excursions'] = self.random_excursions_test(bits)
        
        # 15. Random Excursions Variant Test
        results['random_excursions_variant'] = self.random_excursions_variant_test(bits)
        
        # Итоговая статистика
        self._print_summary(results)
        
        return results
    
    def _print_result(self, test_name, p_value, passed):
        """Вывод результата теста"""
        if self.verbose:
            status = "✓ PASS" if passed else "✗ FAIL"
            print(f"{test_name:<45} p-value: {p_value:>8.6f}  [{status}]")
    
    def _print_summary(self, results):
        """Вывод итоговой статистики"""
        if not self.verbose:
            return
        
        print("\n" + "=" * 80)
        print("ИТОГОВАЯ СТАТИСТИКА NIST ТЕСТОВ")
        print("=" * 80)
        
        passed = sum(1 for r in results.values() 
                    if isinstance(r, dict) and r.get('passed', False))
        total = len(results)
        
        print(f"\nПройдено тестов: {passed}/{total} ({passed/total*100:.1f}%)")
        print(f"\nРекомендация NIST: минимум 96% тестов должны быть пройдены")
        
        if passed / total >= 0.96:
            print("✓ Последовательность соответствует стандартам NIST")
        else:
            print("✗ Последовательность НЕ соответствует стандартам NIST")
        
        print("=" * 80)
    
    # ========== NIST ТЕСТЫ ==========
    
    def frequency_monobit_test(self, bits):
        """Test 1: Frequency (Monobit) Test"""
        n = len(bits)
        s = np.sum(2 * bits - 1)  # Преобразование в +1/-1
        s_obs = abs(s) / np.sqrt(n)
        p_value = erfc(s_obs / np.sqrt(2))
        
        passed = p_value >= 0.01
        self._print_result("1. Frequency (Monobit) Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'statistic': s_obs}
    
    def block_frequency_test(self, bits, M=128):
        """Test 2: Frequency Test within a Block"""
        n = len(bits)
        N = n // M
        
        if N < 1:
            return {'passed': False, 'reason': 'Недостаточно данных'}
        
        blocks = bits[:N*M].reshape(N, M)
        pi = np.sum(blocks, axis=1) / M
        chi_squared = 4 * M * np.sum((pi - 0.5)**2)
        p_value = gammaincc(N/2, chi_squared/2)
        
        passed = p_value >= 0.01
        self._print_result("2. Block Frequency Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'chi_squared': chi_squared}
    
    def runs_test(self, bits):
        """Test 3: Runs Test"""
        n = len(bits)
        pi = np.sum(bits) / n
        
        if abs(pi - 0.5) >= 2 / np.sqrt(n):
            return {'passed': False, 'reason': 'Предварительный тест не пройден'}
        
        v_obs = np.sum(bits[:-1] != bits[1:]) + 1
        p_value = erfc(abs(v_obs - 2*n*pi*(1-pi)) / (2*np.sqrt(2*n)*pi*(1-pi)))
        
        passed = p_value >= 0.01
        self._print_result("3. Runs Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'runs': v_obs}
    
    def longest_run_test(self, bits):
        """Test 4: Test for the Longest Run of Ones in a Block"""
        n = len(bits)
        
        if n < 128:
            return {'passed': False, 'reason': 'Недостаточно данных'}
        
        # Параметры для разных длин
        if n < 6272:
            M, K = 8, 3
            v_values = [1, 2, 3, 4]
            pi_values = [0.2148, 0.3672, 0.2305, 0.1875]
        elif n < 750000:
            M, K = 128, 5
            v_values = [4, 5, 6, 7, 8, 9]
            pi_values = [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
        else:
            M, K = 10000, 6
            v_values = [10, 11, 12, 13, 14, 15, 16]
            pi_values = [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]
        
        N = n // M
        blocks = bits[:N*M].reshape(N, M)
        
        # Подсчет самых длинных серий единиц в каждом блоке
        longest_runs = []
        for block in blocks:
            max_run = 0
            current_run = 0
            for bit in block:
                if bit == 1:
                    current_run += 1
                    max_run = max(max_run, current_run)
                else:
                    current_run = 0
            longest_runs.append(max_run)
        
        # Частоты
        v_counts = np.zeros(len(v_values))
        for run in longest_runs:
            for i, v in enumerate(v_values):
                if run <= v:
                    v_counts[i] += 1
                    break
            else:
                v_counts[-1] += 1
        
        chi_squared = np.sum((v_counts - N * np.array(pi_values))**2 / (N * np.array(pi_values)))
        p_value = gammaincc(K/2, chi_squared/2)
        
        passed = p_value >= 0.01
        self._print_result("4. Longest Run Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'chi_squared': chi_squared}
    
    def binary_matrix_rank_test(self, bits, M=32, Q=32):
        """Test 5: Binary Matrix Rank Test"""
        n = len(bits)
        N = n // (M * Q)
        
        if N < 1:
            return {'passed': False, 'reason': 'Недостаточно данных'}
        
        # Подсчет рангов
        fm = 0  # Полный ранг
        fm1 = 0  # Ранг M-1
        
        for i in range(N):
            block = bits[i*M*Q:(i+1)*M*Q].reshape(M, Q)
            rank = np.linalg.matrix_rank(block)
            if rank == M:
                fm += 1
            elif rank == M - 1:
                fm1 += 1
        
        chi_squared = ((fm - 0.2888*N)**2 / (0.2888*N) +
                      (fm1 - 0.5776*N)**2 / (0.5776*N) +
                      ((N - fm - fm1) - 0.1336*N)**2 / (0.1336*N))
        
        p_value = np.exp(-chi_squared / 2)
        passed = p_value >= 0.01
        
        self._print_result("5. Binary Matrix Rank Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'chi_squared': chi_squared}
    
    def dft_test(self, bits):
        """Test 6: Discrete Fourier Transform (Spectral) Test"""
        n = len(bits)
        x = 2 * bits - 1  # Преобразование в +1/-1
        
        # FFT
        from scipy.fft import fft
        spectrum = fft(x)
        half = n // 2
        modulus = np.abs(spectrum[:half])
        
        # Порог
        tau = np.sqrt(np.log(1/0.05) * n)
        
        # Подсчет
        n0 = 0.95 * n / 2
        n1 = np.sum(modulus < tau)
        
        d = (n1 - n0) / np.sqrt(n * 0.95 * 0.05 / 4)
        p_value = erfc(abs(d) / np.sqrt(2))
        
        passed = p_value >= 0.01
        self._print_result("6. DFT (Spectral) Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'statistic': d}
    
    def non_overlapping_template_test(self, bits, template=None, m=9):
        """Test 7: Non-overlapping Template Matching Test"""
        n = len(bits)
        
        if template is None:
            template = np.ones(m, dtype=int)
        
        m = len(template)
        M = 128
        N = n // M
        
        if N < 1:
            return {'passed': False, 'reason': 'Недостаточно данных'}
        
        # Ожидаемые значения
        mu = (M - m + 1) / (2**m)
        sigma_squared = M * ((1/(2**m)) - ((2*m-1)/(2**(2*m))))
        
        # Подсчет совпадений в каждом блоке
        blocks = bits[:N*M].reshape(N, M)
        w_counts = []
        
        for block in blocks:
            count = 0
            i = 0
            while i <= M - m:
                if np.array_equal(block[i:i+m], template):
                    count += 1
                    i += m  # Non-overlapping
                else:
                    i += 1
            w_counts.append(count)
        
        chi_squared = np.sum((np.array(w_counts) - mu)**2) / sigma_squared
        p_value = gammaincc(N/2, chi_squared/2)
        
        passed = p_value >= 0.01
        self._print_result("7. Non-overlapping Template Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'chi_squared': chi_squared}
    
    def overlapping_template_test(self, bits, m=9):
        """Test 8: Overlapping Template Matching Test"""
        n = len(bits)
        template = np.ones(m, dtype=int)
        
        M = 1032
        N = n // M
        
        if N < 1:
            return {'passed': False, 'reason': 'Недостаточно данных'}
        
        # Параметры
        lambda_val = (M - m + 1) / (2**m)
        eta = lambda_val / 2
        
        # Подсчет
        blocks = bits[:N*M].reshape(N, M)
        v_counts = np.zeros(6)
        
        for block in blocks:
            count = 0
            for i in range(M - m + 1):
                if np.array_equal(block[i:i+m], template):
                    count += 1
            
            if count <= 4:
                v_counts[count] += 1
            else:
                v_counts[5] += 1
        
        # Pi values для m=9
        pi_values = [0.364091, 0.185659, 0.139381, 0.100571, 0.070432, 0.139865]
        
        chi_squared = np.sum((v_counts - N * np.array(pi_values))**2 / (N * np.array(pi_values)))
        p_value = gammaincc(5/2, chi_squared/2)
        
        passed = p_value >= 0.01
        self._print_result("8. Overlapping Template Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'chi_squared': chi_squared}
    
    def universal_test(self, bits, L=7, Q=1280):
        """Test 9: Maurer's Universal Statistical Test"""
        n = len(bits)
        
        K = n // L - Q
        
        if K < 1000:
            return {'passed': False, 'reason': 'Недостаточно данных'}
        
        # Инициализация таблицы
        T = np.zeros(2**L, dtype=int)
        
        # Инициализация Q блоков
        for i in range(Q):
            block = int(''.join(map(str, bits[i*L:(i+1)*L])), 2)
            T[block] = i + 1
        
        # Обработка K блоков
        sum_log = 0
        for i in range(Q, Q + K):
            block = int(''.join(map(str, bits[i*L:(i+1)*L])), 2)
            sum_log += np.log2(i + 1 - T[block])
            T[block] = i + 1
        
        fn = sum_log / K
        
        # Ожидаемое значение и дисперсия для L=7
        expected = 6.1962507
        variance = 3.125
        
        statistic = (fn - expected) / np.sqrt(variance / K)
        p_value = erfc(abs(statistic) / np.sqrt(2))
        
        passed = p_value >= 0.01
        self._print_result("9. Universal Statistical Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'statistic': statistic}
    
    def linear_complexity_test(self, bits, M=500):
        """Test 10: Linear Complexity Test"""
        n = len(bits)
        N = n // M
        
        if N < 1:
            return {'passed': False, 'reason': 'Недостаточно данных'}
        
        # Berlekamp-Massey для каждого блока
        complexities = []
        
        for i in range(N):
            block = bits[i*M:(i+1)*M]
            L = self._berlekamp_massey(block)
            complexities.append(L)
        
        mu = M / 2 + (9 + (-1)**(M+1)) / 36 - (M / 3 + 2 / 9) / (2**M)
        
        # T values
        t_counts = np.zeros(3)
        for L in complexities:
            T = (-1)**M * (L - mu) + 2/9
            if T <= -2.5:
                t_counts[0] += 1
            elif T <= 2.5:
                t_counts[1] += 1
            else:
                t_counts[2] += 1
        
        pi_values = [0.01047, 0.97906, 0.01047]
        chi_squared = np.sum((t_counts - N * np.array(pi_values))**2 / (N * np.array(pi_values)))
        p_value = gammaincc(1, chi_squared/2)
        
        passed = p_value >= 0.01
        self._print_result("10. Linear Complexity Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'chi_squared': chi_squared}
    
    def _berlekamp_massey(self, bits):
        """Berlekamp-Massey алгоритм"""
        n = len(bits)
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
        
        return L
    
    def serial_test(self, bits, m=16):
        """Test 11: Serial Test"""
        n = len(bits)
        
        def psi_squared(m):
            counts = Counter()
            for i in range(n):
                pattern = tuple(bits[i:(i+m) % n])
                if len(pattern) == m:
                    counts[pattern] += 1
            
            sum_val = 0
            for count in counts.values():
                sum_val += count**2
            
            return (2**m / n) * sum_val - n
        
        psi_m = psi_squared(m)
        psi_m1 = psi_squared(m-1)
        psi_m2 = psi_squared(m-2)
        
        delta1 = psi_m - psi_m1
        delta2 = psi_m - 2*psi_m1 + psi_m2
        
        p_value1 = gammaincc(2**(m-2), delta1/2)
        p_value2 = gammaincc(2**(m-3), delta2/2)
        
        passed = p_value1 >= 0.01 and p_value2 >= 0.01
        self._print_result("11. Serial Test", min(p_value1, p_value2), passed)
        
        return {'p_value': min(p_value1, p_value2), 'passed': passed,
                'p_value1': p_value1, 'p_value2': p_value2}
    
    def approximate_entropy_test(self, bits, m=10):
        """Test 12: Approximate Entropy Test"""
        n = len(bits)
        
        def phi(m):
            counts = Counter()
            for i in range(n):
                pattern = tuple(bits[i:(i+m) % n])
                if len(pattern) == m:
                    counts[pattern] += 1
            
            sum_val = 0
            for count in counts.values():
                if count > 0:
                    sum_val += count * np.log(count / n)
            
            return sum_val / n
        
        apen = phi(m) - phi(m+1)
        
        chi_squared = 2 * n * (np.log(2) - apen)
        p_value = gammaincc(2**(m-1), chi_squared/2)
        
        passed = p_value >= 0.01
        self._print_result("12. Approximate Entropy Test", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'apen': apen}
    
    def cumulative_sums_test(self, bits, mode='forward'):
        """Test 13: Cumulative Sums Test"""
        n = len(bits)
        x = 2 * bits - 1
        
        if mode == 'forward':
            s = np.cumsum(x)
        else:  # backward
            s = np.cumsum(x[::-1])
        
        z = np.max(np.abs(s))
        
        sum_a = 0
        sum_b = 0
        start = int(np.floor((-n/z + 1)/4))
        end = int(np.floor((n/z - 1)/4))
        
        for k in range(start, end + 1):
            sum_a += (stats.norm.cdf((4*k + 1)*z/np.sqrt(n)) - 
                     stats.norm.cdf((4*k - 1)*z/np.sqrt(n)))
            sum_b += (stats.norm.cdf((4*k + 3)*z/np.sqrt(n)) - 
                     stats.norm.cdf((4*k + 1)*z/np.sqrt(n)))
        
        p_value = 1 - sum_a + sum_b
        
        passed = p_value >= 0.01
        self._print_result(f"13. Cumulative Sums ({mode})", p_value, passed)
        
        return {'p_value': p_value, 'passed': passed, 'z': z}
    
    def random_excursions_test(self, bits):
        """Test 14: Random Excursions Test"""
        n = len(bits)
        x = 2 * bits - 1
        s = np.concatenate(([0], np.cumsum(x), [0]))
        
        # Найти циклы
        zeros = np.where(s == 0)[0]
        cycles = len(zeros) - 1
        
        if cycles < 500:
            return {'passed': False, 'reason': 'Недостаточно циклов'}
        
        states = [-4, -3, -2, -1, 1, 2, 3, 4]
        p_values = []
        
        for state in states:
            # Подсчет посещений
            v_counts = []
            for i in range(len(zeros) - 1):
                cycle = s[zeros[i]:zeros[i+1]+1]
                count = np.sum(cycle == state)
                v_counts.append(count)
            
            # Распределение
            observed = np.bincount(v_counts, minlength=6)[:6]
            pi_values = self._get_pi_values(state, cycles)
            
            chi_squared = np.sum((observed - cycles * pi_values)**2 / (cycles * pi_values))
            p_value = gammaincc(2.5, chi_squared/2)
            p_values.append(p_value)
        
        min_p = min(p_values)
        passed = min_p >= 0.01
        
        self._print_result("14. Random Excursions Test", min_p, passed)
        
        return {'p_value': min_p, 'passed': passed, 'cycles': cycles}
    
    def _get_pi_values(self, x, J):
        """Вспомогательная функция для Random Excursions"""
        # Упрощенные значения
        return np.array([0.5, 0.25, 0.125, 0.0625, 0.0312, 0.0313])
    
    def random_excursions_variant_test(self, bits):
        """Test 15: Random Excursions Variant Test"""
        n = len(bits)
        x = 2 * bits - 1
        s = np.concatenate(([0], np.cumsum(x), [0]))
        
        zeros = np.where(s == 0)[0]
        cycles = len(zeros) - 1
        
        if cycles < 500:
            return {'passed': False, 'reason': 'Недостаточно циклов'}
        
        states = list(range(-9, 10))
        states.remove(0)
        p_values = []
        
        for state in states:
            count = np.sum(s == state)
            p_value = erfc(abs(count - cycles) / np.sqrt(2 * cycles * (4 * abs(state) - 2)))
            p_values.append(p_value)
        
        min_p = min(p_values)
        passed = min_p >= 0.01
        
        self._print_result("15. Random Excursions Variant", min_p, passed)
        
        return {'p_value': min_p, 'passed': passed, 'cycles': cycles}


# Интеграция с основным анализатором
def run_nist_battery(sequence, verbose=True):
    """
    Запуск полного пакета NIST тестов на последовательности
    
    Args:
        sequence: numpy array случайных чисел (0-1 или целые)
        verbose: вывод детальной информации
        
    Returns:
        dict: результаты всех NIST тестов
    """
    sequence = np.array(sequence)
    
    # Преобразование в биты
    if sequence.max() > 1:
        sequence = (sequence - sequence.min()) / (sequence.max() - sequence.min())
    
    bits = (sequence > np.median(sequence)).astype(int)
    
    nist = NISTExtendedTests(verbose=verbose)
    return nist.run_all_tests(bits)


if __name__ == "__main__":
    print("\n=== Тестирование NIST SP 800-22 (Расширенный пакет) ===\n")
    
    # --- Тестирование хорошей случайной последовательности ---
    print("1) Хорошая случайная последовательность (numpy.random.random):")
    np.random.seed(42)
    good_sequence = np.random.random(100000)
    good_results = run_nist_battery(good_sequence, verbose=True)
    
    # --- Тестирование плохой последовательности ---
    print("\n2) Плохая последовательность (линейная прогрессия):")
    bad_sequence = np.linspace(0, 1, 100000)
    bad_results = run_nist_battery(bad_sequence, verbose=True)
    
    # --- Итоговое сравнение ---
    print("\n=== Сравнение результатов ===")
    print(f"Пройдено тестов хорошей последовательностью: {sum(1 for r in good_results.values() if r.get('passed', False))}/{len(good_results)}")
    print(f"Пройдено тестов плохой последовательностью: {sum(1 for r in bad_results.values() if r.get('passed', False))}/{len(bad_results)}")
