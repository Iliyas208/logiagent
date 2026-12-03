# API LogiAgent

Интерактивная документация (Swagger) открывается на работающем сервере: http://localhost:8000/docs

Все запросы, кроме входа и статуса, требуют заголовок `Authorization: Bearer <token>`. Токен выдаёт `POST /api/login`. Права проверяет сервер: чужая роль получает `403`, без токена — `401`.

| Роль | Почта (пароль `demo123`) |
|---|---|
| `client` — клиент | client@logiagent.test |
| `manager` — менеджер | manager@logiagent.test |
| `owner` — руководитель | owner@logiagent.test |

## Вход и общее

| Метод | Путь | Кто | Что делает |
|---|---|---|---|
| POST | `/api/login` | все | `{email, password}` → `{token, user}` |
| POST | `/api/logout` | все | удаляет токен |
| GET | `/api/me` | все | пользователь и компания: тариф, использовано, лимит |
| GET | `/api/status` | все | режим агента (`llm` / `rules`), провайдер, модель, порог, режим оплаты |

## Заявки (агент заявок + ML)

| Метод | Путь | Кто | Что делает |
|---|---|---|---|
| POST | `/api/requests` | client | `{text}` → агент разбирает текст, ML определяет срочность и тему. Ответ: `{request, missing, ml, company}`. `402`, если лимит тарифа исчерпан |
| GET | `/api/requests` | все | заявки компании (клиент видит свои) |
| POST | `/api/requests/{id}/cancel` | client | отменить свою заявку (не в пути); `409`, если уже нельзя |

Пример ответа `POST /api/requests`:

```json
{
  "request": {"id": 1066, "origin": "Шымкент", "destination": "Алматы", "weight_t": 20, "date": "2026-12-02",
              "vehicle": "Тентованная фура, 20 т", "confidence": 95, "status": "auto", "urgent": true,
              "agent_mode": "llm:openai/gpt-oss-120b", "km": 737,
              "carriers": [{"name": "ТОО «Қазына Транс»", "price": 243000, "reliability": 0.94}]},
  "missing": [],
  "ml": {"intent": "request", "intent_label": "Заявка на перевозку", "intent_conf": 0.95, "urgent": true, "urgent_conf": 0.98},
  "company": {"plan": "pro", "used": 322, "limit": 3000}
}
```

Статусы заявки: `auto` (создана агентом), `review` (на проверке у менеджера), `confirmed`, `returned` (возвращена клиенту), `transit`, `cancelled`.

## Очередь менеджера

| Метод | Путь | Кто | Что делает |
|---|---|---|---|
| GET | `/api/queue` | manager | заявки на проверке, срочные первыми |
| POST | `/api/requests/{id}/resolve` | manager | `{action: "confirm", fields: {...}}` — дозаполнить и подтвердить; `{action: "return", note}` — вернуть клиенту с комментарием (комментарий обязателен) |

## Агент поддержки

| Метод | Путь | Кто | Что делает |
|---|---|---|---|
| POST | `/api/support` | client | `{message, history}` → `{reply, tools, mode, escalated, ml}` |

Инструменты агента: `get_request`, `list_my_requests`, `search_faq` (база знаний компании), `cancel_request` (только после подтверждения клиента, не для заявок в пути), `escalate_to_manager`. Жалобы (по ML) автоматически передаются менеджеру.

## База знаний

| Метод | Путь | Кто | Что делает |
|---|---|---|---|
| GET | `/api/faq` | owner | ответы компании |
| POST | `/api/faq` | owner | `{title, text}` — добавить |
| PUT | `/api/faq/{id}` | owner | изменить |
| DELETE | `/api/faq/{id}` | owner | удалить |

## Оплата

| Метод | Путь | Кто | Что делает |
|---|---|---|---|
| GET | `/api/billing` | owner | тарифы, текущий тариф, режим (`stripe-test` / `demo`) |
| POST | `/api/billing/checkout` | owner | `{plan}` → `{mode: "stripe", url}` (Stripe Checkout), `demo` или `free` |
| POST | `/api/billing/confirm` | owner | `{session_id}` — проверить сессию Stripe и сменить тариф |
| POST | `/api/billing/demo-pay` | owner | `{plan, card}` — демо-оплата без Stripe, только карта 4242 4242 4242 4242 |
| POST | `/api/stripe/webhook` | Stripe | событие `checkout.session.completed` (если задан `STRIPE_WEBHOOK_SECRET`) |

## Журнал

| Метод | Путь | Кто | Что делает |
|---|---|---|---|
| GET | `/api/admin/overview` | owner | метрики (всего, авто, вручную, в очереди) и последние 40 записей журнала |
| GET | `/api/admin/log.csv` | owner | весь журнал в CSV (разделитель `;`, UTF-8 с BOM — открывается в Excel) |
| POST | `/api/admin/reset` | owner | пересоздать демо-данные |

## Ошибки

Ответ с ошибкой: `{"detail": "текст для пользователя"}`. Коды: `401` — нужен вход, `403` — нет прав, `404` — не найдено, `402` — лимит тарифа, `409` — конфликт (тариф уже подключён), `422` — неверные данные, `502` — Stripe не ответил.
