import numpy as np
from typing import List, Tuple, Dict, Optional

class Quantizer:
    def __init__(self):
        self.min_val = None
        self.max_val = None
        self.n_bins = None
        self.bin_edges = None
        self.bin_centers = None
    
    def quantize(self, data: List[float], n_bins: int = 8) -> Tuple[List[str], Dict, Dict]:
        """
        Квантует вещественные данные в символы конечного алфавита.
        
        Args:
            data: Входной временной ряд
            n_bins: Количество интервалов
            
        Returns:
            (quantized_data, forward_map, reverse_map): 
            - quantized_data: квантованные символы
            - forward_map: преобразование число -> символ
            - reverse_map: преобразование символ -> число (центр интервала)
        """
        if not data:
            raise ValueError("Пустые данные для квантования")
        
        self.min_val = min(data)
        self.max_val = max(data)
        self.n_bins = n_bins
        
        # Создаем интервалы
        self.bin_edges = np.linspace(self.min_val, self.max_val, n_bins + 1)
        self.bin_centers = (self.bin_edges[:-1] + self.bin_edges[1:]) / 2
        
        # Создаем маппинги
        forward_map = {}
        reverse_map = {}
        
        for i in range(n_bins):
            symbol = str(i)
            forward_map[i] = symbol
            reverse_map[symbol] = self.bin_centers[i]
        
        # Квантуем данные
        quantized_data = []
        for value in data:
            # Находим номер интервала
            if value == self.max_val:  # Особый случай для максимального значения
                bin_idx = n_bins - 1
            else:
                normalized = (value - self.min_val) / (self.max_val - self.min_val)
                bin_idx = int(normalized * n_bins)
                bin_idx = max(0, min(bin_idx, n_bins - 1))
            
            quantized_data.append(forward_map[bin_idx])
        
        return quantized_data, forward_map, reverse_map
    
    def dequantize(self, quantized_data: List[str], reverse_map: Dict) -> List[float]:
        """Обратное преобразование квантованных данных"""
        return [reverse_map[symbol] for symbol in quantized_data]
    
    def multi_level_quantize(self, data: List[float], levels: List[int] = None) -> Dict[int, Tuple]:
        """
        Многопороговое квантование для разных уровней детализации.
        
        Args:
            data: Входные данные
            levels: Список уровней квантования (количество интервалов)
            
        Returns:
            Словарь с результатами квантования для каждого уровня
        """
        if levels is None:
            levels = [2, 4, 8, 16]
        
        results = {}
        for n_bins in levels:
            try:
                quantized, forward_map, reverse_map = self.quantize(data, n_bins)
                results[n_bins] = (quantized, forward_map, reverse_map)
            except Exception as e:
                print(f"Ошибка при квантовании с {n_bins} интервалами: {e}")
        
        return results