import numpy as np
from typing import List

class Metrics:
    """Класс для вычисления метрик качества прогнозирования"""
    
    @staticmethod
    def mae(actual: List[float], predicted: List[float]) -> float:
        """Mean Absolute Error (Средняя абсолютная ошибка)"""
        return np.mean(np.abs(np.array(actual) - np.array(predicted)))
    
    @staticmethod
    def rmse(actual: List[float], predicted: List[float]) -> float:
        """Root Mean Square Error (Среднеквадратичная ошибка)"""
        return np.sqrt(np.mean((np.array(actual) - np.array(predicted)) ** 2))
    
    @staticmethod
    def mape(actual: List[float], predicted: List[float]) -> float:
        """Mean Absolute Percentage Error (Средняя абсолютная процентная ошибка)"""
        actual = np.array(actual)
        predicted = np.array(predicted)

        mask = actual != 0
        return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
    
    @staticmethod
    def calculate_confidence_intervals(predictions: List[float], 
                                     residuals: List[float]) -> List[tuple]:
        """
        Вычисляет 95% доверительные интервалы для прогнозов.
        
        Args:
            predictions: Точечные прогнозы
            residuals: Ошибки на валидационной выборке
        
        Returns:
            Список кортежей (нижняя_граница, верхняя_граница)
        """
        std_dev = np.std(residuals)
        intervals = []
        
        for pred in predictions:
            margin = 1.96 * std_dev  # 95% доверительный интервал
            intervals.append((pred - margin, pred + margin))
        
        return intervals