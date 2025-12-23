# src/core/compressor.py
import subprocess
import logging
import os
import tempfile
from typing import List, Dict, Optional

class CompressorManager:
    def __init__(self, logger: logging.Logger = None):
        self.logger = logger or self._setup_logging()
        self.compressors_dir = self._find_compressors_dir()
        self.available_compressors = self._detect_compressors()
        self._log_initialization()
        
    def _setup_logging(self) -> logging.Logger:
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
    
    def _find_compressors_dir(self) -> str:
        possible_paths = [
            os.path.dirname(os.path.abspath(__file__)),  # Текущая папка
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),  # Корень проекта
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "compressors"),  # compressors
            os.getcwd(),  # Рабочая директория
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                for compressor in ["zstd.exe", "7z.exe", "paq8px.exe"]:
                    if os.path.exists(os.path.join(path, compressor)):
                        return path
        
        self.logger.warning("Папка с архиваторами не найдена, используем системные")
        return ""
    
    def _get_compressor_path(self, compressor_name: str) -> str:
        """Получение полного пути к архиватору"""
        if self.compressors_dir and os.path.exists(os.path.join(self.compressors_dir, compressor_name)):
            return os.path.join(self.compressors_dir, compressor_name)
        return compressor_name  # Используем системный путь
    
    def _detect_compressors(self) -> Dict[str, Dict]:
        """Обнаружение доступных архиваторов в системе"""
        compressors_info = {
            'gzip': {
                'command': ['gzip', '-c'],
                'test_cmd': ['gzip', '--version'],
                'description': 'GNU zip compressor (LZ77)',
                'type': 'traditional'
            },
            'bzip2': {
                'command': ['bzip2', '-c'],
                'test_cmd': ['bzip2', '--help'],
                'description': 'Bzip2 compressor (BWT)',
                'type': 'traditional'
            },
            'zstd': {
                'command': [self._get_compressor_path('zstd.exe'), '-c', '--ultra'],
                'test_cmd': [self._get_compressor_path('zstd.exe'), '--version'],
                'description': 'Zstandard (Facebook)',
                'type': 'modern'
            },
            'lz4': {
                'command': [self._get_compressor_path('lz4.exe'), '-c', '-9'],
                'test_cmd': [self._get_compressor_path('lz4.exe'), '--version'],
                'description': 'LZ4 (очень быстрый)',
                'type': 'modern'
            },
            'brotli': {
                'command': [self._get_compressor_path('brotli.exe'), '-c', '-q', '11'],
                'test_cmd': [self._get_compressor_path('brotli.exe'), '--version'],
                'description': 'Brotli (Google)',
                'type': 'modern'
            },
        }
        
        available = {}
        
        for name, info in compressors_info.items():
            try:
                if info.get('file_based', False):
                    if os.path.exists(info['test_cmd'][0]):
                        available[name] = info
                        self.logger.info(f"Обнаружен архиватор: {name} - {info['description']}")
                    continue
                
                result = subprocess.run(
                    info['test_cmd'],
                    capture_output=True,
                    timeout=info.get('timeout', 5),
                    text=True
                )
                
                if result.returncode in [0, 1] or os.path.exists(info['test_cmd'][0]):
                    available[name] = info
                    self.logger.info(f"Обнаружен архиватор: {name} - {info['description']}")
                else:
                    self.logger.warning(f"Архиватор {name} не найден")
                    
            except (subprocess.TimeoutExpired, FileNotFoundError, Exception) as e:
                self.logger.warning(f"Архиватор {name} не доступен: {e}")
                
        return available
    
    def _log_initialization(self):
        """Логирование результатов инициализации"""
        try:
            if self.available_compressors:
                compressors_list = ", ".join(self.available_compressors.keys())
                self.logger.info(f"Инициализация завершена. Доступные архиваторы: {compressors_list}")
            else:
                self.logger.warning("Не обнаружено ни одного доступного архиватора!")
        except Exception as e:
            self.logger.error(f"Ошибка при логировании инициализации: {e}")
    
    def _compress_file_based(self, data: str, compressor: str, temp_dir: str) -> Optional[int]:
        """Сжатие для архиваторов, работающих только с файлами"""
        try:
            compressor_info = self.available_compressors[compressor]
            
            # Создаем временный файл с данными
            input_file = os.path.join(temp_dir, "input.txt")
            output_file = os.path.join(temp_dir, "output.arc")
            
            with open(input_file, 'w', encoding='utf-8') as f:
                f.write(data)
            
            # Заменяем плейсхолдеры в команде
            cmd = []
            for part in compressor_info['command']:
                if part == '-si':  # stdin input
                    cmd.append(f'<{input_file}')
                elif part == 'archive':  # output archive
                    cmd.append(output_file)
                else:
                    cmd.append(part)
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                timeout=compressor_info.get('timeout', 30),
                shell=True,  # Нужен для перенаправления stdin
            )
            
            if result.returncode == 0 and os.path.exists(output_file):
                size = os.path.getsize(output_file) * 8
                return size
            else:
                self.logger.warning(f"Ошибка файлового сжатия {compressor}")
                return None
                
        except Exception as e:
            self.logger.error(f"Исключение при файловом сжатии {compressor}: {e}")
            return None
    
    def get_compressed_size(self, data: str, compressor: str) -> Optional[int]:
        """Сжимает строку и возвращает размер в битах"""
        if not data:
            self.logger.warning("Получены пустые данные для сжатия")
            return None
            
        if compressor not in self.available_compressors:
            self.logger.error(f"Архиватор '{compressor}' не доступен")
            return None
        
        compressor_info = self.available_compressors[compressor]
        
        # Для файловых архиваторов используем отдельный метод
        if compressor_info.get('file_based', False):
            with tempfile.TemporaryDirectory() as temp_dir:
                return self._compress_file_based(data, compressor, temp_dir)
        
        try:
            cmd = compressor_info['command']
            
            # Передаем данные через stdin
            result = subprocess.run(
                cmd,
                input=data.encode('utf-8'),
                capture_output=True,
                timeout=compressor_info.get('timeout', 10),
            )
            
            if result.returncode == 0:
                compressed_size = len(result.stdout)
                self.logger.debug(f"Успешное сжатие {compressor}: {len(data)} -> {compressed_size} байт")
                return compressed_size * 8  # Возвращаем в битах
            else:
                error_msg = result.stderr.decode('utf-8', errors='ignore')[:100]
                self.logger.warning(f"Ошибка сжатия {compressor}: {error_msg}")
                return None
                
        except subprocess.TimeoutExpired:
            self.logger.error(f"Таймаут при сжатии {compressor}")
            return None
        except Exception as e:
            self.logger.error(f"Исключение при работе с {compressor}: {e}")
            return None
    
    def get_available_compressors(self) -> List[str]:
        return list(self.available_compressors.keys())
    
    def get_compressors_by_type(self, compressor_type: str) -> List[str]:
        """Получить архиваторы по типу"""
        return [name for name, info in self.available_compressors.items() 
                if info.get('type') == compressor_type]
    
    def compress_multiple(self, data: str, compressors: List[str] = None) -> Dict[str, Optional[int]]:
        if compressors is None:
            compressors = self.get_available_compressors()
        
        self.logger.info(f"Многократное сжатие данных: {len(data)} символов")
        
        results = {}
        for compressor in compressors:
            results[compressor] = self.get_compressed_size(data, compressor)
            
        successful = [k for k, v in results.items() if v is not None]
        if successful:
            self.logger.info(f"Успешное сжатие: {', '.join(successful)}")
        
        return results
    
    def __repr__(self) -> str:
        compressors = self.get_available_compressors()
        traditional = self.get_compressors_by_type('traditional')
        modern = self.get_compressors_by_type('modern')
        neural = self.get_compressors_by_type('neural')
        
        return (f"CompressorManager(available={len(compressors)}, "
                f"traditional={len(traditional)}, modern={len(modern)}, neural={len(neural)})")