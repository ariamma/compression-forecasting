import pandas as pd
import numpy as np
from typing import List, Optional, Union
import yfinance as yf

class DataLoader:
    """Класс для загрузки и подготовки временных рядов"""
    
    @staticmethod
    def load_csv(filepath: str, column: str = 'Close') -> List[float]:
        """
        Загрузка данных из CSV файла.
        
        Args:
            filepath: Путь к CSV файлу
            column: Название колонки с данными
            
        Returns:
            Список значений временного ряда
        """
        try:
            df = pd.read_csv(filepath)
            if column not in df.columns:
                raise ValueError(f"Колонка '{column}' не найдена в файле")
            return df[column].dropna().tolist()
        except Exception as e:
            print(f"Ошибка загрузки CSV: {e}")
            return []
    
    @staticmethod
    def load_yahoo_finance(symbol: str, period: str = '1y') -> List[float]:
        """
        Загрузка финансовых данных с Yahoo Finance.
        
        Args:
            symbol: Тикер (например, 'AAPL', 'BTC-USD')
            period: Период ('1d', '1mo', '1y', etc)
            
        Returns:
            Список цен закрытия
        """
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period)
            return data['Close'].dropna().tolist()
        except Exception as e:
            print(f"Ошибка загрузки данных Yahoo Finance: {e}")
            return []
    
    @staticmethod
    def generate_synthetic_data(length: int = 100, 
                              trend: float = 0.0, 
                              seasonality: bool = False) -> List[float]:
        """
        Генерация синтетических данных для тестирования.
        
        Args:
            length: Длина ряда
            trend: Тренд (наклон)
            seasonality: Добавить сезонность
            
        Returns:
            Синтетический временной ряд
        """
        time = np.arange(length)
        data = 10 + trend * time + np.random.normal(0, 1, length)
        
        if seasonality:
            seasonal = 2 * np.sin(2 * np.pi * time / 20)
            data += seasonal
        
        return data.tolist()
    
    @staticmethod
    def generate_integer_data(length: int = 100) -> List[float]:
        
        data = np.random.randint(0, 2, length)
        
        return data.tolist()
    
    
    
    @staticmethod
    def apply_differencing(data: List[float]) -> List[float]:
        """Применяет первую разность для удаления тренда"""
        return [data[i] - data[i-1] for i in range(1, len(data))]
    
    @staticmethod
    def apply_smoothing(data: List[float], window: int = 3) -> List[float]:
        """Применяет скользящее среднее для сглаживания"""
        if window >= len(data):
            return data
        
        smoothed = []
        for i in range(len(data)):
            if i < window:
                smoothed.append(data[i])
            else:
                window_data = data[i-window:i]
                smoothed.append(sum(window_data) / window)
        
        return smoothed