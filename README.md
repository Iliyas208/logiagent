# LogiAgent

ИИ-агенты для обработки заявок и обращений клиентов в логистике.

## Описание

Веб-система для небольших экспедиторских компаний. Агенты на базе LLM берут на себя рутину сотрудников, а сложные случаи передают человеку:

1. **Агент заявок** достаёт маршрут, вес, дату, тип машины и адрес из текста клиента, считает уверенность и подбирает перевозчика с ценой. Если уверенность ниже порога (80%), заявка уходит менеджеру.
2. **Агент поддержки** отвечает клиенту о статусе груза. Он сам решает, какие инструменты вызвать: статус заявки, список заявок, поиск в базе знаний компании, отмена заявки (только после подтверждения клиента), передача менеджеру.
3. **ML-классификатор** (scikit-learn) определяет тему и срочность каждого сообщения: срочные заявки поднимаются наверх в очереди менеджера, жалобы в чате сразу уходят менеджеру. Подробности и метрики — в [ml/report.md](ml/report.md).

Менеджер проверяет только сложные заявки и при возврате пишет клиенту, что уточнить. Руководитель видит журнал решений и метрики, правит базу знаний и оплачивает тариф. Что сделано и что дальше — в [docs/milestone-3.md](docs/milestone-3.md).

Проект является продолжением дипломной темы «Разработка информационной системы автоматизации бизнес-процессов предприятия с использованием ИИ-агентов».

## Команда

| Участник | Роль |
|---|---|
| Rakhymzhan Iliyas | Team Lead, AI-агенты |
| Kakharman Dias | Backend, DevOps / QA |
| Keneskhanov Yerkebulan | ML, Frontend |

В таблице вся команда дипломного проекта. Курсовой проект по дисциплине Project Research защищают двое, зоны ответственности на защите:

| Участник | За что отвечает |
|---|---|
| Rakhymzhan Iliyas | агенты, архитектура сервера, веб-интерфейс |
| Kakharman Dias | классификаторы, база данных, тесты, проверка на 36 заявках ([evaluation](evaluation/summary.md)), Docker |

Контакт тимлида: Telegram @Rakhymzhaniliyas

## Запуск

Нужны Python 3.11+ и PostgreSQL (см. «База данных» ниже).

```bash
cd backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env          # затем впишите ключи, см. ниже
.venv/bin/uvicorn app.main:app --reload
```

Откройте http://localhost:8000 и войдите под одной из демо-ролей (пароль у всех `demo123`):

| Роль | Почта | Что доступно |
|---|---|---|
| Клиент | client@logiagent.test | новая заявка, мои заявки, чат с агентом поддержки |
| Менеджер | manager@logiagent.test | очередь заявок, где агент не уверен (срочные первыми) |
| Руководитель | owner@logiagent.test | журнал решений и метрики, база знаний, тариф и оплата |

Через Docker (сайт + PostgreSQL с pgvector в контейнерах): `docker compose up --build`.

### База данных

Основная база — **PostgreSQL**. Таблицы и демо-данные создаются сами при первом запуске сервера.

Локально (macOS, Homebrew):
```bash
brew install postgresql@16 && brew services start postgresql@16
createuser -P logiagent          # пароль: logiagent (или свой — тогда поменяйте его в .env)
createdb -O logiagent logiagent
```
Windows: установщик с https://www.postgresql.org/download/windows/, затем те же пользователь и база через pgAdmin или `psql`.

В `backend/.env`:
```
DATABASE_URL=postgresql+psycopg://logiagent:logiagent@localhost:5432/logiagent
```
Если `DATABASE_URL` пустой, сервер использует файл SQLite `backend/logiagent.db` — удобно для быстрого запуска без PostgreSQL. В IntelliJ IDEA базу можно открыть на панели **Database** (Data Source → PostgreSQL).

### Ключи (backend/.env)

- `GROQ_API_KEY` — **бесплатный** вариант: ключ Groq (https://console.groq.com/keys). Агенты работают на модели `GROQ_MODEL` (по умолчанию `openai/gpt-oss-120b`).
- `ANTHROPIC_API_KEY` — ключ Claude API (платный, https://console.anthropic.com). Если задан, используется вместо Groq. Модель — `CLAUDE_MODEL` (по умолчанию `claude-opus-5-5`; дешевле — `claude-haiku-5-5`).
- Без обоих ключей агенты работают на запасных правилах, и интерфейс прямо показывает «Агент: правила». Выбрать провайдера явно: `AGENT_MODE=groq`, `claude` или `rules`.
- `STRIPE_SECRET_KEY` — **только тестовый** ключ Stripe (`sk_test_...`), живые ключи сервер не принимает. Без ключа работает встроенная демо-оплата. С ключом тариф оплачивается через Stripe Checkout тестовой картой `4242 4242 4242 4242`.
- `STRIPE_WEBHOOK_SECRET` — необязательно. Для вебхука `checkout.session.completed` на `/api/stripe/webhook` (локально: `stripe listen --forward-to localhost:8000/api/stripe/webhook`). Без него тариф подтверждается при возврате со страницы Stripe.

Файл `.env` в git не попадает.

### Тесты

```bash
cd backend
.venv/bin/python -m pytest -q
```

LLM и Stripe в тестах подменены, ключи и интернет не нужны. API описан в [docs/api.md](docs/api.md), интерактивно — http://localhost:8000/docs. По умолчанию тесты идут на временной SQLite; чтобы прогнать их на PostgreSQL, задайте `TEST_DATABASE_URL` (отдельная база, например `logiagent_test`: она очищается перед каждым тестом). В GitHub Actions тесты на каждый push идут на обеих базах.

## Стек

- Backend: Python, FastAPI, SQLAlchemy
- БД: PostgreSQL (SQLAlchemy, драйвер psycopg 3); в Docker — образ с pgvector для RAG (Milestone 3)
- LLM: Groq (GPT-OSS 120B, бесплатно) или Claude API — структурированный вывод для агента заявок, вызов инструментов для агента поддержки
- ML: scikit-learn — классификаторы темы и срочности (TF-IDF по символьным n-граммам + логистическая регрессия)
- Оплата: Stripe Checkout, тестовый режим, подписка по тарифам
- Frontend: одна страница на HTML/CSS/JS по макету из Figma, светлая и тёмная тема, анимация интерфейса
- DevOps: Docker, GitHub Actions

## Структура

```
frontend/index.html     веб-кабинет: главная, вход, клиент, менеджер, база знаний, тарифы, оплата, журнал
backend/app/main.py     API: вход и роли, заявки, очередь, поддержка, база знаний, оплата, журнал
backend/app/ml.py       подключение ML-классификаторов к серверу
backend/app/agents/     intake.py (агент заявок), support.py (агент поддержки), rules.py (запасной режим), geo.py (расстояния, перевозчики)
backend/app/billing.py  Stripe Checkout и демо-оплата
backend/app/db.py       модели БД и демо-данные
backend/tests/          тесты API
docs/                   api.md (все эндпоинты), architecture.md (схемы), milestone-2.md, milestone-3.md, presentation.html
ml/                     классификаторы темы и срочности: intents.py (данные и модель), train.py (обучение и отчёт), report.md (метрики)
```

## Ветки

- `main` — стабильная версия
- `dev` — основная ветка разработки; фичи вливаются через pull request
