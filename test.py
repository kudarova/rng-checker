"""
Скрипт для тестирования различных генераторов псевдослучайных чисел
Использует random_analyzer.py для комплексного анализа
"""

import numpy as np
import time
from random_analyzer import RandomnessAnalyzer

class PRNGTester:
    """
    Класс для тестирования различных генераторов псевдослучайных чисел
    """
    
    def __init__(self, sample_size=10000):
        self.sample_size = sample_size
        self.analyzer = RandomnessAnalyzer(verbose=False)
        self.results = {}
        
    def test_all_generators(self):
        """Тестирование всех доступных генераторов"""
        
        print("=" * 100)
        print("СРАВНИТЕЛЬНЫЙ АНАЛИЗ ГЕНЕРАТОРОВ ПСЕВДОСЛУЧАЙНЫХ ЧИСЕЛ")
        print("=" * 100)
        print(f"Размер выборки: {self.sample_size}")
        print()
        
        generators = [
            ("NumPy Default (MT19937)", self.numpy_default),
            ("NumPy PCG64", self.numpy_pcg64),
            ("NumPy Philox", self.numpy_philox),
            ("NumPy SFC64", self.numpy_sfc64),
            ("Linear Congruential (LCG)", self.lcg),
            ("Xorshift", self.xorshift),
            ("Xorshift128+", self.xorshift128plus),
            ("Middle Square", self.middle_square),
            ("Blum Blum Shub", self.blum_blum_shub),
            ("Плохой генератор (линейный)", self.bad_linear),
            ("Идеальный (квантовая симуляция)", self.quantum_like)
        ]
        
        summary = []
        
        for name, generator in generators:
            print("\n" + "=" * 100)
            print(f"ТЕСТИРОВАНИЕ: {name}")
            print("=" * 100)
            
            start_time = time.time()
            
            try:
                sequence = generator()
                results = self.analyzer.analyze(sequence)
                generation_time = time.time() - start_time
                
                score = results['quality_score']['score']
                verdict = results['verdict']['verdict']
                
                self.results[name] = {
                    'score': score,
                    'verdict': verdict,
                    'time': generation_time,
                    'details': results
                }
                
                # Краткая сводка
                print(f"\n📊 РЕЗУЛЬТАТ: {score:.1f}/100 - {verdict}")
                print(f"⏱️  Время генерации и анализа: {generation_time:.2f} сек")
                print(f"✓ Пройдено тестов: {results['quality_score']['passed_tests']}/{results['quality_score']['total_tests']}")
                
                summary.append({
                    'name': name,
                    'score': score,
                    'verdict': verdict,
                    'time': generation_time
                })
                
            except Exception as e:
                print(f"❌ ОШИБКА: {str(e)}")
                self.results[name] = {'error': str(e)}
        
        # Итоговая таблица
        self._print_summary_table(summary)
        
        return self.results
    
    def _print_summary_table(self, summary):
        """Вывод итоговой таблицы результатов"""
        print("\n\n" + "=" * 100)
        print("ИТОГОВАЯ СРАВНИТЕЛЬНАЯ ТАБЛИЦА")
        print("=" * 100)
        
        # Сортировка по баллу
        summary_sorted = sorted(summary, key=lambda x: x['score'], reverse=True)
        
        print(f"\n{'Место':<6} {'Генератор':<40} {'Балл':<10} {'Вердикт':<20} {'Время, с':<10}")
        print("-" * 100)
        
        for i, result in enumerate(summary_sorted, 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            print(f"{medal:<6} {result['name']:<40} {result['score']:>6.1f}/100  {result['verdict']:<20} {result['time']:>8.2f}")
        
        print("\n" + "=" * 100)
        print("ВЫВОДЫ:")
        print("=" * 100)
        
        best = summary_sorted[0]
        worst = summary_sorted[-1]
        
        print(f"\n🏆 Лучший генератор: {best['name']} ({best['score']:.1f}/100)")
        print(f"⚠️  Худший генератор: {worst['name']} ({worst['score']:.1f}/100)")
        
        excellent = [s for s in summary if s['score'] >= 90]
        good = [s for s in summary if 75 <= s['score'] < 90]
        poor = [s for s in summary if s['score'] < 60]
        
        print(f"\n📈 Отличные генераторы (≥90): {len(excellent)}")
        print(f"📊 Хорошие генераторы (75-89): {len(good)}")
        print(f"📉 Плохие генераторы (<60): {len(poor)}")
        
        print("\n" + "=" * 100)
    
    # ========== ГЕНЕРАТОРЫ ==========
    
    def numpy_default(self):
        """NumPy Default Generator (MT19937)"""
        np.random.seed(int(time.time() * 1000) % (2**32))
        return np.random.random(self.sample_size)
    
    def numpy_pcg64(self):
        """NumPy PCG64 Generator"""
        rng = np.random.Generator(np.random.PCG64(int(time.time() * 1000) % (2**64)))
        return rng.random(self.sample_size)
    
    def numpy_philox(self):
        """NumPy Philox Generator"""
        rng = np.random.Generator(np.random.Philox(int(time.time() * 1000) % (2**64)))
        return rng.random(self.sample_size)
    
    def numpy_sfc64(self):
        """NumPy SFC64 Generator"""
        rng = np.random.Generator(np.random.SFC64(int(time.time() * 1000) % (2**64)))
        return rng.random(self.sample_size)
    
    def lcg(self):
        """Linear Congruential Generator (классический LCG)"""
        # Параметры из Numerical Recipes
        a = 1664525
        c = 1013904223
        m = 2**32
        
        seed = int(time.time() * 1000) % m
        sequence = []
        x = seed
        
        for _ in range(self.sample_size):
            x = (a * x + c) % m
            sequence.append(x / m)
        
        return np.array(sequence)
    
    def xorshift(self):
        """Xorshift Generator (простая версия)"""
        seed = int(time.time() * 1000) % (2**32) or 1
        sequence = []
        x = seed
        
        for _ in range(self.sample_size):
            x ^= (x << 13) & 0xFFFFFFFF
            x ^= (x >> 17) & 0xFFFFFFFF
            x ^= (x << 5) & 0xFFFFFFFF
            sequence.append(x / (2**32))
        
        return np.array(sequence)
    
    def xorshift128plus(self):
        """Xorshift128+ Generator (более современная версия)"""
        seed = int(time.time() * 1000)
        s0 = seed & 0xFFFFFFFFFFFFFFFF or 1
        s1 = (seed >> 32) & 0xFFFFFFFFFFFFFFFF or 2
        
        sequence = []
        
        for _ in range(self.sample_size):
            x = s0
            y = s1
            s0 = y
            x ^= (x << 23) & 0xFFFFFFFFFFFFFFFF
            x ^= (x >> 17) & 0xFFFFFFFFFFFFFFFF
            x ^= y ^ (y >> 26)
            s1 = x
            result = (s0 + s1) & 0xFFFFFFFFFFFFFFFF
            sequence.append(result / (2**64))
        
        return np.array(sequence)
    
    def middle_square(self):
        """Middle Square Method (Джон фон Нейман)"""
        seed = int(time.time() * 1000) % (10**8)
        sequence = []
        x = seed
        
        for _ in range(self.sample_size):
            x_squared = x * x
            x_str = str(x_squared).zfill(16)
            middle = x_str[4:12]
            x = int(middle)
            sequence.append(x / (10**8))
        
        return np.array(sequence)
    
    def blum_blum_shub(self):
        """Blum Blum Shub Generator (криптографически стойкий)"""
        # Простые числа p и q (оба ≡ 3 mod 4)
        p = 499  # Простое, ≡ 3 mod 4
        q = 547  # Простое, ≡ 3 mod 4
        M = p * q
        
        seed = int(time.time() * 1000) % M or 2
        sequence = []
        x = seed
        
        for _ in range(self.sample_size):
            x = (x * x) % M
            sequence.append(x / M)
        
        return np.array(sequence)
    
    def bad_linear(self):
        """Плохой генератор (линейная последовательность с малым шумом)"""
        base = np.linspace(0, 1, self.sample_size)
        noise = np.random.normal(0, 0.02, self.sample_size)
        sequence = base + noise
        return np.clip(sequence, 0, 1)
    
    def quantum_like(self):
        """Имитация квантового генератора (максимально случайный)"""
        # Используем комбинацию нескольких источников энтропии
        np.random.seed(None)  # Используем системную энтропию
        
        # Многократное перемешивание
        sequence = np.random.random(self.sample_size)
        
        # Дополнительное перемешивание через криптографическую функцию
        for i in range(len(sequence)):
            # Используем побитовые операции для дополнительного перемешивания
            val = int(sequence[i] * (2**32))
            val ^= (val << 13)
            val ^= (val >> 17)
            val ^= (val << 5)
            sequence[i] = (val & 0xFFFFFFFF) / (2**32)
        
        return sequence


def main():
    """Главная функция для запуска тестов"""
    
    print("""
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║                                                                              ║
    ║     ПРОФЕССИОНАЛЬНЫЙ АНАЛИЗАТОР КАЧЕСТВА ГЕНЕРАТОРОВ СЛУЧАЙНЫХ ЧИСЕЛ        ║
    ║                                                                              ║
    ║  Комплексное тестирование с использованием:                                 ║
    ║  • Статистических тестов (Chi-square, KS, Anderson-Darling)                 ║
    ║  • Тестов на независимость (Runs, Autocorrelation, Serial)                  ║
    ║  • Теории информации (Shannon/ApEn/Sample Entropy)                          ║
    ║  • Спектрального анализа (FFT, DFT)                                         ║
    ║  • Криптографических тестов (Linear Complexity, Binary Matrix Rank)         ║
    ║  • Дополнительных тестов (Gap, Poker, Coupon Collector)                     ║
    ║  • Анализа предсказуемости (ML-based)                                       ║
    ║                                                                              ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Выбор размера выборки
    print("\nВыберите размер выборки для тестирования:")
    print("1. Быстрый тест (5,000 чисел) - ~30 секунд")
    print("2. Стандартный тест (10,000 чисел) - ~1 минута")
    print("3. Полный тест (50,000 чисел) - ~5 минут")
    
    choice = input("\nВаш выбор (1-3, Enter для стандартного): ").strip()
    
    sample_sizes = {'1': 5000, '2': 10000, '3': 50000}
    sample_size = sample_sizes.get(choice, 10000)
    
    print(f"\n🚀 Запуск тестирования с выборкой {sample_size} чисел...\n")
    
    tester = PRNGTester(sample_size=sample_size)
    results = tester.test_all_generators()
    
    # Сохранение результатов
    print("\n💾 Результаты сохранены в переменной 'results'")
    print("📝 Для детального анализа конкретного генератора используйте:")
    print("   results['Имя генератора']['details']")
    
    return results


if __name__ == "__main__":
    # Запуск главной функции
    results = main()

    # При желании можно добавить вывод краткой сводки в консоль
    print("\n🔹 Краткая сводка результатов по всем генераторам:")
    for name, data in results.items():
        if 'score' in data:
            print(f"{name}: {data['score']:.1f}/100 - {data['verdict']}")
        else:
            print(f"{name}: Ошибка - {data.get('error', 'неизвестная причина')}")
