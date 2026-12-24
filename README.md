# Исследование влияния области лёгких и технических артефактов на классификацию ренгенограмм

План:
1. Изучение [данных](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) и EDA
2. Изучение существующих подходов для решения поставленной задачи, первые прототипы ML-моделей
3. Исследование и реализация более сложных подходов к решению задачи
4. Планирование архитектуры итогового сервиса
5. Создание сервиса с имплементацией лучшего ML-решения
6. Эксперименты с DL-архитектурами, выбор и тюнинг лучшей/лучших архитектур
7. Финализация решения

Куратор: Мария Герасимова

Состав: Болоников Арсений, Балаян Степан, Миронов Сергей, Тодосиева Татьяна

## HTTP-сервис моделей

Сервис принимает снимок и возвращает предсказанный класс и вектор вероятностей классов.

! Это учебный проект, результаты его предсказаний нельзя интерпретировать как как диагноз.

### Инсталляция Docker

Выполните из корня репозитория

```bash
python3 scripts/init_env.py  # генерируем секреты
docker compose build         # собираем образы образов
docker compose up -d         # запускаем контейнеры
docker compose logs -f       # смотрим логи
```

Проверка готовности — [GET /health](http://127.0.0.1:8000/health).

Compose запускает PostgreSQL, применяет миграции Alembic и поднимает сервис модели с HTTP-API.

Скрипт создаёт `.env` по [шаблону](.env.example) и заполняет недостающие секреты. Порт задаётся в `API_PORT` в `.env`, по умолчанию 8000.

### Примеры запросов

#### Swagger UI

1. Откройте [Swagger UI](http://127.0.0.1:8000/docs) → [**POST /forward**](http://127.0.0.1:8000/docs#/Predictions/forward_forward_post) -> _Try it out_.
2. В поле _file_ выберите PNG или JPEG до 10 МиБ и 16 мегапикселей.
3. Нажмите _Execute_. В _Response body_ появятся id запроса, вероятный класс, все вероятности и время обработки.
4. Для доступа к истории нажмите _Authorize_, введите `ADMIN_USERNAME` и `ADMIN_PASSWORD` из `.env`, это приведёт к выдаче вам JWT-токена.

#### curl

```bash
API=http://127.0.0.1:8000
curl -fsS "$API/health"
curl -fsS -F 'file=@<вставьте путь до файла, например ./xray.png>' "$API/forward"
curl -fsS "$API/stats"
```

Без снимка можно проверить загрузку на тестовом PNG из контейнера.

```bash
docker compose exec -T api python -c \
  'import sys; from PIL import Image; Image.linear_gradient("L").save(sys.stdout.buffer, "PNG")' \
  | curl -fsS -F 'file=@-;filename=gradient.png;type=image/png' "$API/forward"
```

Для просмотра истории введите пароль из `.env`. В примере используется стандартное имя `admin`.

```bash
printf 'Password: '
read -rs PASSWORD
TOKEN=$(curl -fsS "$API/token" --data-urlencode 'username=admin' \
  --data-urlencode "password=$PASSWORD" \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')
unset PASSWORD
curl -fsS -H "Authorization: Bearer $TOKEN" "$API/history?limit=5"
```

## Ручки API

| Метод и путь | Назначение | Доступ |
| --- | --- | --- |
| `GET /health` | Готовность модели и БД | Открытый |
| `GET /info` | Название модели и список классов | Открытый |
| `POST /forward` | Классификация снимка и запись результата (`201`) | Открытый |
| `GET /stats` | Число предсказаний, частоты классов и p50, p95, p99 времени обработки в мс | Открытый |
| `POST /token` | Выдача JWT по полям формы `username` и `password` | По паролю |
| `GET /history` | История от новых записей к старым, параметры `label`, `limit` (1–100), `offset` | JWT |
| `GET /history/{prediction_id}` | Одно предсказание по `id` | JWT |
| `DELETE /history` | Удаление всей истории и сброс статистики | JWT |

В БД сохраняются только успешные предсказания без исходных снимков.

### Локальная разработка

Для запуска без Docker нужны [uv](https://docs.astral.sh/uv/) и Python из [.python-version](.python-version).
По умолчанию используется SQLite (`predictions.sqlite3`). Для другой БД задайте `DATABASE_URL`.

```bash
python3 scripts/init_env.py
uv sync --locked
uv run alembic upgrade head
uv run uvicorn radiography.main:create_app --factory --reload
```

#### Проверки

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest -q
```

Код сервиса расположен в [src/radiography](src/radiography), миграции в [migrations](migrations),
тесты в [tests](tests).

### Данные и модель

Проект исследует влияние области лёгких и технических артефактов на классификацию
снимков из [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database).

Сейчас сервис использует [ResNet-18/tune_orig_3](models/total_runs/tune_orig_3.pt).
Модель обрабатывает весь снимок на CPU. Классы — `COVID`, `Lung_Opacity`, `Normal`, `Viral Pneumonia`.
Данная модель показала macro-$F_1$ равный $0.97$ на validation и $0.96$ на test.

[EDA](notebooks/EDA.ipynb) · [Линейная модель](notebooks/baselineLinearPixel.ipynb) · [ResNet-18](notebooks/baselineResNet18.ipynb)
