# VLKR_TQ# VLKR-TQ (TurboQuant) 🚀

**Extreme 7-bit Polar Quantization System for NVIDIA Turing GPUs (GTX 1650)**

EDIS-TQ (Enchanted Dual Intelligence System - TurboQuant) - система экстремального сжатия и инференса нейронных сетей, оптимизированная для видеокарт БЕЗ тензорных ядер.

## 🎯 Целевое железо

- **GPU:** NVIDIA GTX 1650 (4GB VRAM, Compute Capability 7.5, Turing Architecture)
- **CPU:** AMD Ryzen 5 2600 (12 потоков)
- **RAM:** 32GB DDR4

## 🧮 Математическая основа

### Полярное квантование (Polar Quantization)

Вместо традиционного квантования в декартовых координатах, VLKR-TQ использует полярное представление весов:

1. **Группировка в пары:** Веса `(w_2i, w_2i+1)` рассматриваются как точки на плоскости
2. **Полярная трансформация:**
   - Амплитуда: `r = sqrt(w_2i² + w_2i+1² + ε)`
   - Фаза: `θ = atan2(w_2i+1, w_2i)`

3. **Квантование:**
   - **Амплитуда (2 бита):** Логарифмическая шкала для сохранения точности на малых весах
   - **Фаза (5 бит):** 32 равномерных сектора на окружности 2π

4. **Упаковка:** 7 бит на пару весов → ~0.875 байт/параметр

### Инференс через Look-Up Table

```
Result = r_weight × r_input × cos(θ_weight - θ_input)
```

Разность фаз всегда попадает в 32 дискретных значения → используем предвычисленную таблицу косинусов в Constant Memory GPU.

## 📊 Характеристики

| Параметр | Значение |
|----------|----------|
| Целевая модель | Phi-3 Mini 3.8B |
| Размер квантованной модели | ~3.3GB |
| Использование VRAM | <3.8GB (с KV-кешем) |
| Целевая скорость | >10 tokens/sec |
| Битность | 7 бит (2 амплитуда + 5 фаза) |

## 🚀 Быстрый старт

### Установка

```bash
# Клонирование репозитория
git clone <repo-url>
cd VLKR-QUANT

# Установка зависимостей
pip install -r requirements.txt

# Компиляция CUDA-ядер
python setup.py build_ext --inplace
```

### Квантование модели

```bash
# Скачайте Phi-3 Mini в формате Safetensors
# Поместите в директорию models/

# Запуск квантования
python -m src.cli quantize \
    --model-path models/phi-3-mini \
    --output quantized_phi3.vlkr \
    --verbose
```

### Инференс

```bash
# Интерактивный режим
python -m src.cli inference \
    --model quantized_phi3.vlkr \
    --interactive

# Генерация с промптом
python -m src.cli inference \
    --model quantized_phi3.vlkr \
    --prompt "Explain quantum computing" \
    --max-tokens 256
```

## 🏗️ Архитектура проекта

```
VLKR-QUANT/
├── src/
│   ├── polar_math.py          # Математическое ядро полярного квантования
│   ├── quantizer.py           # Основной квантовщик весов
│   ├── cuda_wrapper.py        # Python-обертка для CUDA
│   ├── memory_manager.py      # LRU-кеш и управление VRAM
│   ├── swap_manager.py        # Асинхронная подкачка через pinned memory
│   ├── inference_engine.py    # Движок инференса
│   ├── benchmark.py           # Профилирование и бенчмарки
│   └── cli.py                 # CLI-интерфейс
├── cuda/
│   ├── polar_kernel.cu        # CUDA-ядро для Turing
│   ├── polar_kernel.h         # Заголовочный файл
│   └── CMakeLists.txt         # Сборка CUDA
├── tests/
│   ├── test_quantization.py   # Тесты квантования
│   ├── test_accuracy.py       # Валидация точности
│   └── test_inference.py      # End-to-end тесты
├── docs/
│   ├── Architecture.md        # Детальная архитектура
│   ├── Usage.md              # Примеры использования
│   └── Format.md             # Формат квантованных файлов
├── models/                    # Директория для моделей
├── plans/                     # Планы разработки
└── requirements.txt
```

## 🔧 Технические особенности

### CUDA-оптимизации для Turing (CC 7.5)

- **Constant Memory:** Таблица косинусов `__constant__ float d_lut_cos[32]`
- **Shared Memory Tiling:** Минимизация обращений к глобальной памяти
- **Loop Unrolling:** `#pragma unroll` для максимальной утилизации ядер
- **Bit Manipulation:** Быстрая распаковка через побитовые операции

### Управление памятью (4GB VRAM)

- **LRU-кеш:** Интеллектуальное управление блоками весов
- **Автоматический свопинг:** Выгрузка в RAM при >80% VRAM
- **Pinned Memory:** Быстрая передача через PCIe 3.0
- **Асинхронные стримы:** Параллельная загрузка данных
- **Prefetching:** Предзагрузка следующих блоков

## 📈 Бенчмарки

```bash
# Запуск полного набора бенчмарков
python -m src.benchmark --model quantized_phi3.vlkr --full

# Профилирование CUDA-ядер
python -m src.benchmark --model quantized_phi3.vlkr --profile-cuda

# Тест свопинга памяти
python -m src.benchmark --model quantized_phi3.vlkr --test-swap
```

## 🧪 Тестирование

```bash
# Запуск всех тестов
pytest tests/ -v

# Тест точности квантования
pytest tests/test_accuracy.py -v

# End-to-end тест инференса
pytest tests/test_inference.py -v
```

## 📚 Документация

- [Архитектура и математика](docs/Architecture.md)
- [Руководство по использованию](docs/Usage.md)
- [Формат квантованных файлов](docs/Format.md)

## ⚡ Производительность

Целевые метрики на GTX 1650:

- **Скорость генерации:** >10 tokens/sec
- **Latency (первый токен):** <500ms
- **Использование VRAM:** <3.8GB
- **Потеря точности:** MSE контролируется по слоям

## 🛠️ Требования

- Python 3.9+
- CUDA Toolkit 11.8+
- PyTorch 2.0+
- NVIDIA GPU с Compute Capability 7.5+ (Turing или новее)

## 📝 Лицензия

MIT License

## 🤝 Вклад

Проект находится в активной разработке. Pull requests приветствуются!

---

**VLKR-TQ** - Когда 4GB VRAM достаточно для запуска LLM 🚀
