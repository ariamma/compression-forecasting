# test_predictor_direct.py
import sys
import os

project_root = os.path.dirname(os.path.abspath(__file__))
src_path = os.path.join(project_root, 'src')
sys.path.insert(0, src_path)

from src.core.compressor import CompressorManager
from src.core.predictor import TimeSeriesPredictor

def test_one_symbol(predictor, available_compressors, alphabet, history, expected_symbol):
    print(f"Алфавит: {alphabet}")
    print(f"История: '{history}'")
    
    try:
        next_val, probs = predictor.predict_next_value(
            history=history,
            alphabet=alphabet,
            compressors=available_compressors[:1]
        )
        
        print(f"\nРЕЗУЛЬТАТ:")

        idx = int(round(next_val))
        if 0 <= idx < len(alphabet):
            predicted_symbol = alphabet[idx]
            print(f"Предсказанный символ: '{predicted_symbol}',", predicted_symbol == expected_symbol)
        
        print(f"\nВЕРОЯТНОСТИ ВСЕХ СИМВОЛОВ:")
        for symbol, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            print(f"  '{symbol}': {prob:.4f}")
        print("\n")        

    except Exception as e:
        print(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()
    
def test(predictor, available_compressors, alphabet, history, horizon):
    print(f"Алфавит: {alphabet}")
    print(f"История: '{history}'")
    print(f"Предсказываем {horizon} шагов вперед...")
    
    try:
        best_sequence, best_probability, sequence_probabilities = predictor.predict_sequence_exhaustive(
            history=history,
            alphabet=alphabet,
            horizon=horizon,
            compressors=available_compressors[:1]
        )
        
        print(f"\nРЕЗУЛЬТАТЫ predict_sequence_exhaustive:")
        print(f"Лучшая последовательность: '{best_sequence}'")
        print(f"Вероятность лучшей последовательности: {best_probability}")
        
        # Покажем топ-10 последовательности
        print(f"\nТоп-10 последовательности:")
        sorted_probs = sorted(sequence_probabilities.items(), key=lambda x: x[1], reverse=True)[:10]
        for seq, prob in sorted_probs:
            print(f"  '{seq}': {prob}")

    except Exception as e:
        print(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()

def test_direct_symbols():
    """Тест predictor напрямую на символьных данных"""

    compressor = CompressorManager()
    available = compressor.get_available_compressors()
    print(f"Доступные архиваторы: {available}")
    
    if not available:
        print("Нет доступных архиваторов!")
        return

    predictor = TimeSeriesPredictor(compressor)
    
    alphabet = ['0']
    history = ''
    test_one_symbol(predictor, available, alphabet, history, '0')
    
    alphabet = ['0', '1']
    history = ''
    test_one_symbol(predictor, available, alphabet, history, '0')
    
    alphabet = ['0', '1']
    history = '0000000000000000'
    test_one_symbol(predictor, available, alphabet, history, '0')
    
    alphabet = ['0', '1']
    history = '0' * 50 + '1' + '0' * 50
    test_one_symbol(predictor, available, alphabet, history, '1')
    
    alphabet = ['0', '1']
    history = '0' * 50 + '1' + '0' * 49
    test_one_symbol(predictor, available, alphabet, history, '0')
        
    alphabet = ['0', '1']
    history = '0' * 49 + '1' + '0' * 50
    test_one_symbol(predictor, available, alphabet, history, '0')
        
    alphabet = ['0', '1']
    history = '0' * 10 + '1' + '0' * 89
    test_one_symbol(predictor, available, alphabet, history, '0')
    
    alphabet = ['A', 'B']
    history = 'ABABAB' * 100
    test_one_symbol(predictor, available, alphabet, history, 'A')

    alphabet = ['X', "Y", "Z"]
    history = 'XXXXX'
    test_one_symbol(predictor, available, alphabet, history, 'X')

    alphabet = ['0', '1', '2']
    history = '010101'
    test_one_symbol(predictor, available, alphabet, history, '0')
    
    alphabet = ['0', '1', '2', '3', '4']
    history = '012' * 1000
    horizon = 3
    test(predictor, available, alphabet, history, horizon)
    


def debug_internals():
    """Отладочная информация о внутренней работе"""

    # Простейший тест
    alphabet = ['A', 'B']
    history = 'A'
    
    compressor = CompressorManager()
    available = compressor.get_available_compressors()
    
    if not available:
        return
    
    predictor = TimeSeriesPredictor(compressor)
    
    print(f"Алфавит: {alphabet}")
    print(f"История: '{history}'")

    print(f"\n1. Вычисляем длины кодов для каждого кандидата:")
    
    compressor_name = available[0]
    print(f"Используем архиватор: {compressor_name}")
    
    for candidate in alphabet:
        full_sequence = history + candidate
        print(f"\nКандидат '{candidate}':")
        print(f"  Полная последовательность: '{full_sequence}'")
        
        # Сжимаем
        length = compressor.get_compressed_size(full_sequence, compressor_name)
        print(f"  Длина сжатия: {length} бит" if length is not None else "  Ошибка сжатия")
    
    print(f"\n2. Запускаем predictor...")
    try:
        next_val, probs = predictor.predict_next_value(
            history=history,
            alphabet=alphabet,
            compressors=[compressor_name]
        )
        
        print(f"Результат:")
        print(f"  Предсказанный индекс: {next_val:.4f}")
        print(f"  Вероятности: {probs}")
        
    except Exception as e:
        print(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()

def test_edge_cases():
    """Тест граничных случаев"""
    print("\n" + "="*60)
    print("ТЕСТ ГРАНИЧНЫХ СЛУЧАЕВ")
    print("="*60)
    
    compressor = CompressorManager()
    available = compressor.get_available_compressors()
    
    if not available:
        return
    
    predictor = TimeSeriesPredictor(compressor)
    
    # Тест 1: Пустая история
    print("\n1. Тест с пустой историей:")
    alphabet = ['A', 'B']
    history = ''
    
    try:
        next_val, probs = predictor.predict_next_value(
            history=history,
            alphabet=alphabet,
            compressors=available[:1]
        )
        print(f"   История: '' (пустая)")
        print(f"   Результат: индекс={next_val:.4f}, вероятности={probs}")
    except Exception as e:
        print(f"   Ошибка: {e}")
    
    # Тест 2: Большой алфавит
    print("\n2. Тест с большим алфавитом:")
    alphabet = [str(i) for i in range(10)]  # 0-9
    history = '0123456789'
    
    try:
        next_val, probs = predictor.predict_next_value(
            history=history,
            alphabet=alphabet,
            compressors=available[:1]
        )
        print(f"   Алфавит: {alphabet}")
        print(f"   История: '{history}'")
        print(f"   Результат: индекс={next_val:.4f}")
        
        # Покажем топ-3 вероятности
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]
        print(f"   Топ-3 вероятности: {sorted_probs}")
        
    except Exception as e:
        print(f"   Ошибка: {e}")
    
    # Тест 3: Длинная история
    print("\n3. Тест с очень длинной историей:")
    alphabet = ['0', '1']
    history = '01010101010101010101'  # 20 символов
    
    try:
        next_val, probs = predictor.predict_next_value(
            history=history,
            alphabet=alphabet,
            compressors=available[:1]
        )
        print(f"   История: '{history[:10]}...' ({len(history)} символов)")
        print(f"   Результат: индекс={next_val:.4f}")
        print(f"   Вероятности: {probs}")
        
    except Exception as e:
        print(f"   Ошибка: {e}")

if __name__ == "__main__":
    
    test_direct_symbols()