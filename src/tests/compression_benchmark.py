# src/tests/compression_benchmark.py
import sys
import os
import logging
import time
import csv
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.core.compressor import CompressorManager

class CompressionBenchmark:
    """
    Класс для комплексного тестирования и бенчмаркинга архиваторов
    """
    
    def __init__(self, compressor_manager: CompressorManager = None):
        """
        Инициализация бенчмарка
        
        Args:
            compressor_manager: Экземпляр CompressorManager (создается автоматически если None)
        """
        self.compressor_manager = compressor_manager or CompressorManager()
        self.logger = logging.getLogger(__name__)
        self.results_df = None
        self.test_patterns = self._generate_test_patterns()
        
    def _generate_test_patterns(self) -> Dict[str, str]:
        """Генерация тестовых паттернов данных"""
        return {
            # 1-5: Простые повторяющиеся паттерны
            "01_pattern": "0101010101010101010101010101010101010101",
            "ABC_pattern": "ABCABCABCABCABCABCABCABCABCABCABCABCABC",
            "123_pattern": "123123123123123123123123123123123123123",
            "AAAA_pattern": "AAAAAAAAAABBBBBBBBBBCCCCCCCCCCDDDDDDDDDD",
            "abcd_pattern": "abcdabcdabcdabcdabcdabcdabcdabcdabcdabcd",
            
            # 6-10: Текстовые паттерны
            "hello_world": "Hello World Hello World Hello World Hello World",
            "lorem_ipsum": "Lorem ipsum dolor sit amet consectetur adipiscing elit",
            "python_code": "def test_function(x): return x * 2 + 1 for i in range(10)",
            "english_text": "The quick brown fox jumps over the lazy dog multiple times",
            "repeated_word": "test test test test test test test test test test test",
            
            # 11-15: Числовые паттерны
            "sequential_numbers": "0123456789012345678901234567890123456789",
            "fibonacci_like": "112358132134558914423337761098715972584",
            "prime_numbers": "2357111317192329313741434753596167717379",
            "decimal_numbers": "3.1415926535897932384626433832795028841971",
            "binary_pattern": "0001101100011011000110110001101100011011",
            
            # 16-20: Сложные и смешанные паттерны
            "mixed_alphanum": "A1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q7R8S9T0",
            "special_chars": "!@#$%^&*()_+-=[]{}|;:,.<>?/~`!@#$%^&*()_+",
            "unicode_mix": "Hello 世界 Привет 🌍 你好 Bonjour 🎯 Test",
            "long_repetition": "XYZ" * 50,
            "random_like": "M7pK2qR9sL4tW1uV8xN3yZ6bA0cD5eF7gH2j"
        }
    
    def run_benchmark(self, show_progress: bool = False) -> pd.DataFrame:
        """
        Запуск комплексного бенчмарка
        
        Args:
            show_progress: Показывать ли прогресс выполнения
            
        Returns:
            DataFrame с результатами тестирования
        """
        available_compressors = self.compressor_manager.get_available_compressors()
        if not available_compressors:
            self.logger.error("Нет доступных архиваторов для тестирования")
            return pd.DataFrame()
        
        results = []
        total_tests = len(self.test_patterns) * len(available_compressors)
        completed_tests = 0
        
        self.logger.info(f"Запуск бенчмарка: {len(self.test_patterns)} паттернов, "
                        f"{len(available_compressors)} архиваторов")
        
        start_time = time.time()
        
        for pattern_name, test_data in self.test_patterns.items():
            pattern_results = {
                'pattern_name': pattern_name, 
                'pattern_length': len(test_data),
                'pattern_preview': test_data[:20] + '...' if len(test_data) > 20 else test_data
            }
            
            if show_progress:
                pattern_num = list(self.test_patterns.keys()).index(pattern_name) + 1
                print(f"Паттерн {pattern_num}/20: '{pattern_name}'")
                print(f"Данные: '{test_data[:5]}...'")
            
            for compressor in available_compressors:
                try:
                    compressed_size = self.compressor_manager.get_compressed_size(test_data, compressor)
                    
                    if compressed_size is not None:
                        original_size = len(test_data) * 8
                        compression_ratio = compressed_size / original_size
                        pattern_results[compressor] = compression_ratio
                        
                        if show_progress:
                            status = "🟢" if compression_ratio < 0.5 else "🟡" if compression_ratio < 0.8 else "🔴"
                            print(f"   {status} {compressor:10}: коэф {compression_ratio:.4f}")
                    else:
                        pattern_results[compressor] = np.nan
                        if show_progress:
                            print(f"   ❌ {compressor:10}: ошибка")
                        
                except Exception as e:
                    pattern_results[compressor] = np.nan
                    if show_progress:
                        print(f"   💥 {compressor:10}: исключение - {e}")
                
                completed_tests += 1
                if show_progress:
                    progress = (completed_tests / total_tests) * 100
                    print(f"Прогресс: {progress:.1f}%", end='\r')
            
            results.append(pattern_results)
        
        # Создаем DataFrame
        self.results_df = pd.DataFrame(results)
        
        # Переупорядочиваем колонки для лучшего отображения
        columns = ['pattern_name', 'pattern_length', 'pattern_preview'] + available_compressors
        self.results_df = self.results_df[columns]
        
        end_time = time.time()
        self.benchmark_time = end_time - start_time
        
        self.logger.info(f"Бенчмарк завершен за {self.benchmark_time:.1f} секунд")
        return self.results_df
    
    def save_results_csv(self, filename: str = None) -> str:
        """
        Сохранение результатов в CSV файл
        
        Args:
            filename: Имя файла (автогенерация если None)
            
        Returns:
            Путь к сохраненному файлу
        """
        if self.results_df is None:
            self.logger.error("Сначала запустите бенчмарк с помощью run_benchmark()")
            return ""
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"results/compression_results_{timestamp}.csv"
        
        try:
            self.results_df.to_csv(filename, index=False, encoding='utf-8')
            return filename
        except Exception as e:
            self.logger.error(f"Ошибка сохранения CSV: {e}")
            return ""
    
    def save_formatted_csv(self, filename: str = None) -> str:
        """
        Создание отформатированного CSV с красивым отображением
        
        Args:
            filename: Имя файла (автогенерация если None)
            
        Returns:
            Путь к сохраненному файлу
        """
        if self.results_df is None:
            self.logger.error("Сначала запустите бенчмарк с помощью run_benchmark()")
            return ""
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"results/compression_benchmark_{timestamp}.csv"
        
        try:
            with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                
                # Заголовок
                writer.writerow(["КОМПРЕССИЯ ДАННЫХ - ТЕСТИРОВАНИЕ АРХИВАТОРОВ"])
                writer.writerow([f"Дата тестирования: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"])
                writer.writerow([f"Время выполнения: {self.benchmark_time:.1f} секунд"])
                writer.writerow([])
                
                # Заголовки таблицы
                compressors = [col for col in self.results_df.columns if col not in 
                             ['pattern_name', 'pattern_length', 'pattern_preview']]
                headers = ["№", "Паттерн", "Длина", "Пример"] + compressors
                writer.writerow(headers)
                
                # Данные
                for i, (_, row) in enumerate(self.results_df.iterrows(), 1):
                    data_row = [
                        i,
                        row['pattern_name'],
                        row['pattern_length'],
                        row['pattern_preview']
                    ]
                    
                    for compressor in compressors:
                        ratio = row[compressor]
                        if not pd.isna(ratio):
                            data_row.append(f"{ratio:.4f}")
                        else:
                            data_row.append("ОШИБКА")
                    
                    writer.writerow(data_row)
                
                # Итоговая статистика
                writer.writerow([])
                writer.writerow(["СТАТИСТИКА:"])
                
                # Средние коэффициенты сжатия
                writer.writerow(["Средние коэффициенты сжатия:"])
                avg_ratios = self._calculate_average_ratios()
                for compressor, avg_ratio in avg_ratios.items():
                    writer.writerow([f"{compressor}: {avg_ratio:.4f}"])
                
                # Лучший архиватор для каждого паттерна
                writer.writerow([])
                writer.writerow(["Лучшие архиваторы по паттернам:"])
                best_by_pattern = self._get_best_by_pattern()
                for pattern_name, (best_comp, best_ratio) in best_by_pattern.items():
                    pattern_num = list(self.test_patterns.keys()).index(pattern_name) + 1
                    writer.writerow([f"Паттерн {pattern_num}: {best_comp} ({best_ratio:.4f})"])
            
            return filename
            
        except Exception as e:
            self.logger.error(f"Ошибка создания форматированного CSV: {e}")
            return ""
    
    def _calculate_average_ratios(self) -> Dict[str, float]:
        """Расчет средних коэффициентов сжатия для каждого архиватора"""
        if self.results_df is None:
            return {}
        
        compressors = [col for col in self.results_df.columns if col not in 
                      ['pattern_name', 'pattern_length', 'pattern_preview']]
        
        avg_ratios = {}
        for compressor in compressors:
            valid_ratios = self.results_df[compressor].dropna()
            if len(valid_ratios) > 0:
                avg_ratios[compressor] = valid_ratios.mean()
        
        return avg_ratios
    
    def _get_best_by_pattern(self) -> Dict[str, tuple]:
        """Получение лучшего архиватора для каждого паттерна"""
        if self.results_df is None:
            return {}
        
        compressors = [col for col in self.results_df.columns if col not in 
                      ['pattern_name', 'pattern_length', 'pattern_preview']]
        
        best_by_pattern = {}
        for _, row in self.results_df.iterrows():
            pattern_name = row['pattern_name']
            compressors_data = {comp: row[comp] for comp in compressors if not pd.isna(row[comp])}
            
            if compressors_data:
                best_comp = min(compressors_data, key=compressors_data.get)
                best_ratio = compressors_data[best_comp]
                best_by_pattern[pattern_name] = (best_comp, best_ratio)
        
        return best_by_pattern
    
    def generate_summary_report(self) -> str:
        """
        Генерация текстового сводного отчета
        
        Returns:
            Текст отчета
        """
        if self.results_df is None:
            return "Нет данных для отчета. Сначала запустите бенчмарк."
        
        
        compressors = [col for col in self.results_df.columns if col not in 
                      ['pattern_name', 'pattern_length', 'pattern_preview']]
        
        # Общая статистика
        report_lines = []
        report_lines.append(f"Всего протестировано:")
        report_lines.append(f"  - Паттернов: {len(self.results_df)}")
        report_lines.append(f"  - Архиваторов: {len(compressors)}")
        report_lines.append(f"  - Время выполнения: {self.benchmark_time:.1f} секунд")
        
        # Рейтинг архиваторов
        report_lines.append("\nРЕЙТИНГ АРХИВАТОРОВ (по среднему коэффициенту сжатия):")
        avg_ratios = self._calculate_average_ratios()
        
        if avg_ratios:
            sorted_compressors = sorted(avg_ratios.items(), key=lambda x: x[1])
            
            for i, (compressor, avg_ratio) in enumerate(sorted_compressors, 1):
                improvement = ""
                if i > 1:
                    best_ratio = sorted_compressors[0][1]
                    improvement_pct = ((avg_ratio - best_ratio) / best_ratio) * 100
                    improvement = f"(+{improvement_pct:+.1f}%)"
                
                report_lines.append(f"{compressor:10}: {avg_ratio:.4f} {improvement}")
        
        # Лучшие по категориям
        report_lines.append("\nЛУЧШИЕ АРХИВАТОРЫ ПО КАТЕГОРИЯМ:")
        categories = {
            "Повторяющиеся": ["01_pattern", "ABC_pattern", "123_pattern", "AAAA_pattern", "abcd_pattern"],
            "Текстовые": ["hello_world", "lorem_ipsum", "python_code", "english_text", "repeated_word"],
            "Числовые": ["sequential_numbers", "fibonacci_like", "prime_numbers", "decimal_numbers", "binary_pattern"],
            "Сложные": ["mixed_alphanum", "special_chars", "unicode_mix", "long_repetition", "random_like"]
        }
        
        for category, patterns in categories.items():
            category_data = self.results_df[self.results_df['pattern_name'].isin(patterns)]
            if not category_data.empty:
                best_for_category = {}
                for compressor in compressors:
                    valid_ratios = category_data[compressor].dropna()
                    if len(valid_ratios) > 0:
                        best_for_category[compressor] = valid_ratios.mean()
                
                if best_for_category:
                    best_comp = min(best_for_category, key=best_for_category.get)
                    best_ratio = best_for_category[best_comp]
                    report_lines.append(f"{category:15}: {best_comp} ({best_ratio:.4f})")
        
        return "\n".join(report_lines)
    
    def get_available_compressors(self) -> List[str]:
        """Получение списка доступных архиваторов"""
        return self.compressor_manager.get_available_compressors()
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """Получение DataFrame с результатами"""
        return self.results_df.copy() if self.results_df is not None else pd.DataFrame()
    
    def __repr__(self) -> str:
        """Строковое представление класса"""
        available = len(self.get_available_compressors())
        patterns = len(self.test_patterns)
        status = "готов" if self.results_df is not None else "не запущен"
        
        return (f"CompressionBenchmark(архиваторов={available}, "
                f"паттернов={patterns}, статус={status})")