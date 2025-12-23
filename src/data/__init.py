# src/data/__init__.py
"""
Модули для работы с данными.

Модули:
- loader: Загрузка, генерация и предобработка временных рядов
"""

from .loader import DataLoader

__all__ = [
    'DataLoader',
]