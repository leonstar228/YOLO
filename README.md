# Розпізнавання дорожніх знаків з YOLO11n

Проєкт знаходить знаки на фото й відео. Клас SpeedLimit позначає сам знак без зчитування числа. Crosswalk відповідає знаку пішохідного переходу, а не смугам на дорозі.

## Як запустити

У PowerShell з папки проєкту виконайте

```powershell
.\.venv\Scripts\python.exe predict.py --show
```

Відкриється тестове фото. Натисніть будь-яку клавішу у вікні, щоб завершити перегляд. Без параметра `--show` результат збережеться у `predictions` без відкриття вікна. Для власного фото або відео вкажіть шлях у лапках. Для відео використовується ByteTrack, зупинка перегляду клавішею Q або Esc.

```powershell
.\.venv\Scripts\python.exe predict.py "images\test\road482.png" --conf 0.25 --show
.\.venv\Scripts\python.exe predict.py "C:\video\road.mp4" --show
```

Після перенесення на інший комп’ютер розпакуйте весь ZIP. Спочатку створіть середовище, наприклад з Python 3.13, та встановіть залежності. На цьому комп’ютері середовище вже підготовлено.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Для NVIDIA з підтримкою CUDA 12.6 перед установленням requirements.txt можна встановити збірку PyTorch, використану під час навчання.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
```

## Дані та розмітка

Джерело фото і початкових анотацій Pascal VOC — [Road Sign Detection, Andrew Mvd, Kaggle](https://www.kaggle.com/datasets/andrewmvd/road-sign-detection). Залишено три класи. Кадри зі світлофорами без потрібних знаків використано як фон. Для зменшення дисбалансу обмежено кількість фото лише зі знаками швидкості. Вилучено два схожі кадри за середньою різницею яскравості мініатюр. Фото розподілено за комбінаціями класів з фіксованим seed 42.

| Вибірка | Фото | 0 · Stop | 1 · SpeedLimit | 2 · Crosswalk | Усього рамок |
|---|---:|---:|---:|---:|---:|
| train | 273 | 63 | 183 | 138 | 384 |
| val | 58 | 14 | 42 | 29 | 85 |
| test | 58 | 14 | 38 | 32 | 84 |
| Разом | 389 | 91 | 263 | 199 | 553 |

У [MakeSense.ai](https://www.makesense.ai/) вручну позначено три фото з `makesense/images` — road58, road105, road144. У режимі Object Detection завантажено `makesense/labels.txt`, обведено кожен знак прямокутником і вибрано Actions → Export Annotations → YOLO. Оригінал експорту — `makesense/annotations.zip`. Ці три розмітки замінюють відповідні XML у train. Решту рамок конвертовано скриптом `prepare.py`.

Для додаткових фото збережіть однакові базові назви в `images/train` і `labels/train`, наприклад `sign01.png` та `sign01.txt`. Порядок класів у MakeSense має збігатися з `data.yaml`. Кожен рядок TXT містить номер класу, координати центра x та y, ширину й висоту рамки у частках розмірів фото. Для кадру без цільових об’єктів файл порожній. Для валідації й тесту беріть інші фото.

Датасет уже зібрано. Для повторного створення в чистій папці з кодом і `makesense` покладіть оригінальний архів Kaggle поруч із `prepare.py` під назвою `road-signs.zip` і запустіть скрипт. Він перезаписує однойменні файли вибірок. Вкладений `examples/Test.txt` збережено як приклад формату. Відповідного фото й підтвердження класів для нього немає, тому його виключено з вибірок.

## Навчання й оцінювання

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe evaluate.py
```

Початкові ваги — [yolo11n.pt від Ultralytics](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt). Навчання тривало 30 епох на RTX 3050 Laptop GPU з розміром входу 384, batch 12 і workers 0. Перші 10 блоків заморожено, горизонтальне віддзеркалення вимкнено. За відсутності CUDA скрипт вибирає CPU та batch 4.

Найкращі за валідацією ваги збережено в `YOLODemo/road_signs/weights/best.pt`, останні — у `last.pt`. Графіки й журнал за епохами містяться у `results.png` і `results.csv`. Новий запуск створює окрему папку. Для перевірки нових ваг укажіть її явно, наприклад

```powershell
.\.venv\Scripts\python.exe evaluate.py --weights "YOLODemo\road_signs2\weights\best.pt"
.\.venv\Scripts\python.exe predict.py --weights "YOLODemo\road_signs2\weights\best.pt" --show
```

## Результати на тестових фото

Після 30 епох перевірено `best.pt` на 58 окремих зображеннях із 84 рамками. Ці фото не використовувалися для вибору ваг.

| Клас | Precision | Recall | AP@50 | AP@50–95 |
|---|---:|---:|---:|---:|
| Stop | 100,0% | 98,4% | 99,5% | 95,5% |
| SpeedLimit | 99,2% | 92,1% | 94,4% | 83,5% |
| Crosswalk | 93,7% | 81,3% | 87,7% | 66,9% |
| Середнє за класами | 97,6% | 90,6% | 93,9% | 82,0% |

Precision характеризує частку правильних виявлень, Recall — частку знайдених об’єктів. AP@50 враховує збіг рамок з IoU від 0,50. AP@50–95 усереднює результат за порогами від 0,50 до 0,95. Найчастіше модель пропускає знаки пішохідного переходу. Вибірка невелика й походить з одного набору даних, тому ці показники не гарантують такої самої якості на відео з іншої камери.

[Метрики тесту](YOLODemo/test/metrics.json) · [Матриця помилок](YOLODemo/test/confusion_matrix.png) · [Графіки навчання](YOLODemo/road_signs/results.png)

![Stop](predictions/road88/road88.jpg)
![SpeedLimit](predictions/road116/road116.jpg)
![Crosswalk](predictions/road127/road127.jpg)
