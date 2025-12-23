import numpy as np
from typing import List, Dict, Tuple, Optional, Union, Any
from .compressor import CompressorManager
import itertools
import warnings
from math import log2, exp

class TimeSeriesPredictor:
    def __init__(self, compressor_manager: CompressorManager):
        self.compressor_manager = compressor_manager
    
    def _compute_weighted_probability(self,
                                    sequence: str,
                                    compressors: List[str],
                                    weights: List[float],
                                    min_length: Optional[float] = None) -> float:
        """
        Вычисляет взвешенную вероятность по формуле (3) из статьи.
        P(X) = Σ ω_i * 2^{-|φ_i(X)|} / normalization
        
        Если min_length указан, используется для численной стабильности:
        P(X) = Σ ω_i * 2^{-(|φ_i(X)| - min_length)}
        """
        weighted_prob = 0.0
        valid_compressors = 0
        
        for compressor, weight in zip(compressors, weights):
            length = self.compressor_manager.get_compressed_size(sequence, compressor)
            if length is not None:
                if min_length is not None:
                    weighted_prob += weight * (2 ** (-(length - min_length)))
                else:
                    weighted_prob += weight * (2 ** (-length))
                valid_compressors += 1
        
        # Если ни один компрессор не вернул длину, возвращаем 0
        if valid_compressors == 0:
            return 0.0
        
        return weighted_prob
    
    def predict_next_value(self, 
                         history: str, 
                         alphabet: List[str],
                         compressors: List[str] = None,
                         weights: List[float] = None) -> Tuple[float, Dict[str, float]]:
        """
        Предсказывает следующее значение временного ряда.
        Использует формулу (2) из статьи для условной вероятности:
        
        P(Y|X) = 2^{-|φ(XY)|} / Σ_{Z∈Aʰ} 2^{-|φ(XZ)|}
        
        И формулу (3) для смешивания компрессоров:
        
        P_F(Y|X) = Σ ω_i * 2^{-|φ_i(XY)|} / Σ_{Z∈Aʰ} Σ ω_i * 2^{-|φ_i(XZ)|}
        """
        if compressors is None:
            compressors = self.compressor_manager.get_available_compressors()
        
        if not compressors:
            raise ValueError("Нет доступных архиваторов для прогнозирования")
        
        if weights is None:
            weights = [1.0 / len(compressors)] * len(compressors)
        
        if len(weights) != len(compressors):
            raise ValueError("Длина weights должна совпадать с длиной compressors")
        
        # 1. Собираем все длины для численной стабильности
        all_lengths = []
        for candidate in alphabet:
            candidate_sequence = history + candidate
            for compressor in compressors:
                length = self.compressor_manager.get_compressed_size(candidate_sequence, compressor)
                if length is not None:
                    all_lengths.append(length)
        
        if not all_lengths:
            # Если нет данных, возвращаем равномерное распределение
            uniform_prob = 1.0 / len(alphabet)
            probabilities = {candidate: uniform_prob for candidate in alphabet}
            
            # Возвращаем средний индекс как expected_value
            try:
                symbol_to_value = {symbol: float(symbol) for symbol in alphabet}
                expected_value = sum(symbol_to_value.get(candidate, 0) * uniform_prob 
                                   for candidate in alphabet)
            except ValueError:
                # Если символы не числа, используем их индексы
                symbol_to_index = {symbol: idx for idx, symbol in enumerate(alphabet)}
                expected_value = sum(symbol_to_index.get(candidate, 0) * uniform_prob 
                                   for candidate in alphabet)
            return float(expected_value), probabilities
        
        # Минимальная длина для численной стабильности
        min_length = min(all_lengths)
        
        # 2. Вычисляем взвешенные вероятности для каждого кандидата
        candidate_probs = {}
        total_weighted_prob = 0.0
        
        for candidate in alphabet:
            candidate_sequence = history + candidate
            prob = self._compute_weighted_probability(
                candidate_sequence, compressors, weights, min_length
            )
            candidate_probs[candidate] = prob
            total_weighted_prob += prob
        
        # 3. Нормализуем (это знаменатель формулы (2) и (3))
        probabilities = {}
        if total_weighted_prob > 0:
            for candidate, prob in candidate_probs.items():
                probabilities[candidate] = prob / total_weighted_prob
        else:
            # Если все вероятности нулевые, делаем равномерное распределение
            uniform_prob = 1.0 / len(alphabet)
            probabilities = {candidate: uniform_prob for candidate in alphabet}
            total_weighted_prob = 1.0
        
        # 4. Вычисляем математическое ожидание
        try:
            # Пробуем преобразовать символы в числа
            symbol_to_value = {symbol: float(symbol) for symbol in alphabet}
            expected_value = sum(symbol_to_value.get(candidate, 0) * prob 
                               for candidate, prob in probabilities.items())
        except (ValueError, TypeError):
            # Если символы не числа, используем их индексы в алфавите
            symbol_to_index = {symbol: idx for idx, symbol in enumerate(alphabet)}
            expected_value = sum(symbol_to_index.get(candidate, 0) * prob 
                               for candidate, prob in probabilities.items())
        
        return float(expected_value), probabilities
    
    def predict_sequence_exhaustive(self,
                                  history: str,
                                  alphabet: List[str],
                                  horizon: int = 2,
                                  compressors: List[str] = None,
                                  weights: List[float] = None,
                                  max_combinations: int = 10000) -> Tuple[str, float, Dict[str, float]]:
        """
        Предсказывает несколько следующих символов, проверяя все возможные последовательности.
        Использует формулы (2) и (3) из статьи.
        
        Возвращает: (best_sequence_str, best_probability_float, all_probabilities_dict)
        """
        if compressors is None:
            compressors = self.compressor_manager.get_available_compressors()
        
        if not compressors:
            raise ValueError("Нет доступных архиваторов для прогнозирования")
        
        if weights is None:
            weights = [1.0 / len(compressors)] * len(compressors)
        
        if len(weights) != len(compressors):
            raise ValueError("Длина weights должна совпадать с длиной compressors")
        
        # Проверяем количество комбинаций
        total_combinations = len(alphabet) ** horizon
        if total_combinations == 0:
            raise ValueError("Пустой алфавит")
        
        if total_combinations > max_combinations:
            raise ValueError(f"Слишком много комбинаций: {total_combinations} > {max_combinations}")
        
        print(f"Проверяем все {total_combinations} комбинаций длины {horizon}...")
        
        # Генерируем все возможные последовательности
        all_sequences = [''.join(seq) for seq in itertools.product(alphabet, repeat=horizon)]
        
        # 1. Собираем все длины для численной стабильности
        all_lengths = []
        for sequence in all_sequences:
            full_sequence = history + sequence
            for compressor in compressors:
                length = self.compressor_manager.get_compressed_size(full_sequence, compressor)
                if length is not None:
                    all_lengths.append(length)
        
        if not all_lengths:
            # Если нет данных, возвращаем равномерное распределение
            uniform_prob = 1.0 / len(all_sequences)
            sequence_probabilities = {seq: uniform_prob for seq in all_sequences}
            best_sequence = all_sequences[0]
            best_probability = uniform_prob
            return best_sequence, float(best_probability), sequence_probabilities
        
        min_length = min(all_lengths)
        
        # 2. Вычисляем взвешенные вероятности для каждой последовательности
        sequence_probs = {}
        total_weighted_prob = 0.0
        
        for sequence in all_sequences:
            full_sequence = history + sequence
            prob = self._compute_weighted_probability(
                full_sequence, compressors, weights, min_length
            )
            sequence_probs[sequence] = prob
            total_weighted_prob += prob
        
        # 3. Нормализуем вероятности
        sequence_probabilities = {}
        if total_weighted_prob > 0:
            for sequence, prob in sequence_probs.items():
                sequence_probabilities[sequence] = float(prob / total_weighted_prob)
        else:
            # Если все вероятности нулевые, делаем равномерное распределение
            uniform_prob = 1.0 / len(all_sequences)
            sequence_probabilities = {seq: float(uniform_prob) for seq in all_sequences}
            total_weighted_prob = 1.0
        
        # 4. Находим лучшую последовательность (с наибольшей вероятностью)
        best_sequence = max(sequence_probabilities.items(), key=lambda x: x[1])[0]
        best_probability = float(sequence_probabilities[best_sequence])
        
        return best_sequence, best_probability, sequence_probabilities
    
    def predict_sequence(self, 
                       history: str, 
                       alphabet: List[str], 
                       horizon: int = 1,
                       compressors: List[str] = None,
                       weights: List[float] = None) -> List[float]:
        """
        Предсказывает последовательность значений по одному символу (жадный алгоритм).
        """
        if compressors is None:
            compressors = self.compressor_manager.get_available_compressors()
        
        if weights is None:
            weights = [1.0 / len(compressors)] * len(compressors)
        
        predictions = []
        current_history = history
        
        for step in range(horizon):
            # Получаем распределение вероятностей для следующего символа
            expected_value, probs = self.predict_next_value(
                current_history, alphabet, compressors, weights
            )
            predictions.append(float(expected_value))
            
            # Выбираем наиболее вероятный символ для продолжения последовательности
            most_probable_symbol = max(probs.items(), key=lambda x: x[1])[0]
            current_history += most_probable_symbol
        
        return predictions
    
    def predict_with_confidence_intervals(self,
                                        time_series: List[float],
                                        alphabet_size: int = 8,
                                        horizon: int = 1,
                                        compressors: List[str] = None,
                                        weights: List[float] = None) -> Tuple[List[float], List[float], List[float]]:
        """
        Предсказывает временной ряд с доверительными интервалами.
        Использует стратегию из раздела 2.4 статьи.
        
        Возвращает: (predictions, lower_bounds, upper_bounds)
        """
        if compressors is None:
            compressors = self.compressor_manager.get_available_compressors()
        
        if weights is None:
            weights = [1.0 / len(compressors)] * len(compressors)
        
        # Квантование вещественного ряда
        quantized_series, bin_edges = self._quantize_series(time_series, alphabet_size)
        alphabet = [str(i) for i in range(alphabet_size)]
        
        # Определяем начальный индекс для прогнозирования
        s = len(time_series) // 2
        
        # Собираем остатки для каждого шага прогноза
        residuals = {step: [] for step in range(1, horizon + 1)}
        
        # Делаем прогнозы для всех подпоследовательностей
        for i in range(s, len(time_series) - horizon):
            history_str = ''.join(str(x) for x in quantized_series[:i])
            
            # Прогнозируем horizon шагов вперед
            predictions_quantized = self.predict_sequence(
                history_str, alphabet, horizon, compressors, weights
            )
            
            # Деквантование предсказаний
            predictions_real = self._dequantize_predictions(predictions_quantized, bin_edges)
            
            # Собираем остатки
            for step in range(1, horizon + 1):
                if i + step < len(time_series):
                    residual = time_series[i + step] - predictions_real[step - 1]
                    residuals[step].append(residual)
        
        # Вычисляем стандартные отклонения остатков
        std_deviations = {}
        for step in range(1, horizon + 1):
            if residuals[step]:
                std_deviations[step] = np.std(residuals[step])
            else:
                std_deviations[step] = 0.0
        
        # Делаем финальный прогноз для всей последовательности
        full_history_str = ''.join(str(x) for x in quantized_series)
        final_predictions_quantized = self.predict_sequence(
            full_history_str, alphabet, horizon, compressors, weights
        )
        final_predictions = self._dequantize_predictions(final_predictions_quantized, bin_edges)
        
        # Вычисляем доверительные интервалы
        lower_bounds = []
        upper_bounds = []
        
        for step in range(1, horizon + 1):
            prediction = final_predictions[step - 1]
            std_dev = std_deviations[step]
            lower_bounds.append(prediction - 2 * std_dev)
            upper_bounds.append(prediction + 2 * std_dev)
        
        return final_predictions, lower_bounds, upper_bounds
    
    def _quantize_series(self, 
                        series: List[float], 
                        n_bins: int) -> Tuple[List[int], np.ndarray]:
        """
        Квантует вещественный ряд в целочисленный.
        Возвращает: (quantized_series, bin_edges)
        """
        min_val = min(series)
        max_val = max(series)
        
        # Создаем равномерные интервалы
        bins = np.linspace(min_val, max_val, n_bins + 1)
        
        # Квантуем значения
        quantized = []
        for value in series:
            bin_idx = np.digitize(value, bins) - 1
            # Обработка граничных случаев
            bin_idx = max(0, min(bin_idx, n_bins - 1))
            quantized.append(bin_idx)
        
        return quantized, bins
    
    def _dequantize_predictions(self, 
                              predictions_quantized: List[float], 
                              bin_edges: np.ndarray) -> List[float]:
        """
        Преобразует квантованные предсказания обратно в вещественные значения.
        Использует середины интервалов.
        """
        n_bins = len(bin_edges) - 1
        real_predictions = []
        
        for pred in predictions_quantized:
            # Округляем до ближайшего целого индекса
            bin_idx = int(round(pred))
            bin_idx = max(0, min(bin_idx, n_bins - 1))
            
            # Берем середину интервала
            left = bin_edges[bin_idx]
            right = bin_edges[bin_idx + 1]
            real_value = (left + right) / 2.0
            
            real_predictions.append(real_value)
        
        return real_predictions
    
    def adaptive_prediction(self,
                          history: str,
                          alphabet: List[str],
                          horizon: int = 1,
                          compressors: List[str] = None,
                          delta: float = 0.1,
                          sample_fraction: float = None) -> Tuple[List[float], str]:
        """
        Адаптивное предсказание с использованием time-universal codes.
        Использует алгоритм из раздела 3.1 статьи.
        
        Возвращает: (predictions, best_compressor_name)
        """
        if compressors is None:
            compressors = self.compressor_manager.get_available_compressors()
        
        if not compressors:
            raise ValueError("Нет доступных архиваторов для прогнозирования")
        
        # Вычисляем r - количество символов для выбора лучшего компрессора
        t = len(history)
        if sample_fraction is not None:
            r = int(t * sample_fraction)
        else:
            # Используем формулу из статьи: r = floor(δT / kv)
            # Для простоты используем фиксированную долю
            r = max(1, int(t * delta))
        
        # Выбираем лучший компрессор на первых r символах
        best_compressor = None
        min_length = float('inf')
        
        print(f"Выбираем лучший компрессор на первых {r} символах из {t}...")
        
        sample_history = history[:r]
        
        for compressor in compressors:
            length = self.compressor_manager.get_compressed_size(sample_history, compressor)
            if length is not None and length < min_length:
                min_length = length
                best_compressor = compressor
        
        if best_compressor is None:
            # Если не удалось выбрать, используем все компрессоры
            print("Не удалось выбрать лучший компрессор, используем все")
            predictions = self.predict_sequence(history, alphabet, horizon, compressors)
            return predictions, "all"
        
        print(f"Выбран лучший компрессор: {best_compressor} с длиной {min_length}")
        
        # Используем только лучший компрессор для прогноза
        predictions = self.predict_sequence(history, alphabet, horizon, [best_compressor])
        
        return predictions, best_compressor