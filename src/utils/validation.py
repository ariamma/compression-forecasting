"""
Вспомогательные функции для валидации данных
"""

import os
import subprocess
from typing import List

def check_command_available(command: List[str]) -> bool:
    """
    Проверяет доступность системной команды
    
    Args:
        command: список аргументов команды
        
    Returns:
        True если команда доступна
    """
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5
        )
        return result.returncode in [0, 1]  # 0 - успех, 1 - часто для --help
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False

def safe_delete_file(filepath: str) -> bool:
    """
    Безопасно удаляет файл
    
    Args:
        filepath: путь к файлу
        
    Returns:
        True если файл удален или не существовал
    """
    try:
        if os.path.exists(filepath):
            os.unlink(filepath)
        return True
    except:
        return False