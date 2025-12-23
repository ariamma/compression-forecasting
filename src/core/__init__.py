# src/core/__init__.py
"""
Ядро системы прогнозирования.

Модули:
- compressor: Менеджер архиваторов и работа со сжатием
- predictor: Алгоритмы прогнозирования на основе сжатия
- quantizer: Квантование вещественных данных в символы
"""

from .compressor import CompressorManager
from .predictor import TimeSeriesPredictor
from .quantizer import Quantizer

__all__ = [
    'CompressorManager',
    'TimeSeriesPredictor',
    'Quantizer',
]