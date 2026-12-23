"""API tests. The LLM and Stripe are replaced with fakes, so the tests need no keys and no network.

By default each test gets a fresh SQLite file. Set TEST_DATABASE_URL to run them against PostgreSQL
(the database is wiped before every test), e.g.
TEST_DATABASE_URL=postgresql+psycopg://logiagent:...@localhost:5432/logiagent_test
"""
import json
import os
from datetime import date
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from app import db
from app.agents import intake, rules, support


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "rules")
    monkeypatch.setenv("STRIPE_SECRET_KEY", "")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    url = os.getenv("TEST_DATABASE_URL")
    if url:
        engine = create_engine(url)
        db.Base.metadata.drop_all(engine)
        engine.dispose()
    db.init(url or f"sqlite:///{tmp_path / 'test.db'}")
    from app.main import app
    with TestClient(app) as c:
        yield c


def login(c, who):
    r = c.post("/api/login", json={"email": f"{who}@logiagent.test", "password": db.DEMO_PASSWORD})
    assert r.status_code == 200
    return {"Authorization": "Bearer " + r.json()["token"]}


# ---------- rules fallback ----------

def test_rules_extract_full_request():
    f = rules.extract("Нужно отправить 12 тонн стройматериалов из Алматы в Астану до 25 ноября. "
                      "Нужна фура с тентом, разгрузка на ул. Кабанбай батыра, 12.", date(2026, 11, 18))
    assert (f["origin"], f["destination"], f["weight_t"]) == ("Алматы", "Астана", 12)
    assert f["date"] == "2026-11-25" and f["deadline"]
    assert f["vehicle_type"] == "Тентованная фура, 20 т"
    assert f["unload_address"].startswith("ул. Кабанбай батыра, 12")


def test_rules_kg_and_next_year():
    f = rules.extract("800 кг мебели из Шымкента в Тараз 5 января", date(2026, 11, 18))
    assert f["weight_t"] == 0.8 and f["date"] == "2027-01-05"


# ---------- auth and roles ----------

def test_login_and_roles(client):
    assert client.post("/api/login", json={"email": "client@logiagent.test", "password": "wrong"}).status_code == 401
    assert client.get("/api/me").status_code == 401
    h = login(client, "client")
    assert client.get("/api/me", headers=h).json()["user"]["role"] == "client"
    assert client.get("/api/queue", headers=h).status_code == 403
    assert client.get("/api/admin/overview", headers=h).status_code == 403
    assert client.get("/api/admin/overview", headers=login(client, "owner")).status_code == 200
    assert client.post("/api/requests", headers=login(client, "manager"), json={"text": "12 т из Алматы в Астану"}).status_code == 403
    assert client.post("/api/login", json={"email": "admin@logiagent.test", "password": db.DEMO_PASSWORD}).status_code == 401


# ---------- intake agent ----------

def test_complete_request_is_created_automatically(client):
    h = login(client, "client")
    r = client.post("/api/requests", headers=h, json={"text": "12 тонн из Алматы в Астану до 25 ноября, тент, ул. Абая, 5"}).json()
    req = r["request"]
    assert req["status"] == "auto" and req["agent_mode"] == "rules"
    assert req["id"] == 1056  # numbering continues after the seeded requests (PostgreSQL sequence)
    assert req["confidence"] >= 80 and len(req["carriers"]) == 3 and req["km"] > 1000
    assert r["company"]["used"] == 313


def test_incomplete_request_goes_to_manager(client):
    h = login(client, "client")
    req = client.post("/api/requests", headers=h, json={"text": "Привезите груз в Караганду побыстрее"}).json()["request"]
    assert req["status"] == "review" and req["confidence"] < 80
    queue = client.get("/api/queue", headers=login(client, "manager")).json()
    assert req["id"] in [q["id"] for q in queue]


@pytest.mark.parametrize("text, missing", [
    ("12 т цемента из Шымкента в Тараз, тент, ул. Абая 5", "дата"),
    ("12 т цемента из Шымкента 28 ноября, тент, ул. Абая 5", "маршрут"),
    ("цемент из Шымкента в Тараз 28 ноября, тент, ул. Абая 5", "вес"),
])
def test_missing_required_field_always_goes_to_manager(client, text, missing):
    """Vehicle and address used to lift such requests to exactly 80 points, i.e. past the threshold."""
    r = client.post("/api/requests", headers=login(client, "client"), json={"text": text}).json()
    assert r["missing"] == [missing]
    assert r["request"]["status"] == "review" and r["request"]["confidence"] < 80
    assert missing in r["request"]["reason"] and r["request"]["carriers"] is None


def test_confident_llm_cannot_pass_request_without_date(monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "groq")
    monkeypatch.setattr(intake.groq, "extract", lambda *a: {
        "origin": "Шымкент", "destination": "Тараз", "weight_t": 12, "date": None, "deadline": False,
        "vehicle_type": "Тентованная фура, 20 т", "unload_address": "ул. Абая 5", "cargo": "цемент",
        "confidence": 99, "missing": [], "comment": ""})
    out = intake.process("12 т цемента из Шымкента в Тараз, тент, ул. Абая 5", [], date(2026, 11, 1))
    assert out["status"] == "review" and out["confidence"] == 79 and out["reason"] == "Не хватает: дата"


def _llm(monkeypatch, **kw):
    raw = {"origin": "Шымкент", "destination": "Караганда", "weight_t": 8, "date": "2026-12-24", "deadline": False,
           "vehicle_type": "Тентованная фура, 20 т", "unload_address": "ул. Ермекова, 14", "cargo": "мука",
           "confidence": 95, "missing": [], "comment": ""} | kw
    monkeypatch.setenv("AGENT_MODE", "groq")
    monkeypatch.setattr(intake.groq, "extract", lambda *a: raw)


def test_date_invented_by_llm_is_dropped(monkeypatch):
    """Found in evaluation/: the model answered "tomorrow" for a request that had no date at all."""
    _llm(monkeypatch)
    out = intake.process("Перевезти 8 тонн муки из Шымкента в Караганду, тент, ул. Ермекова, 14.", [], date(2026, 12, 23))
    assert out["fields"]["date"] is None and out["status"] == "review" and out["reason"] == "Не хватает: дата"


@pytest.mark.parametrize("when", ["завтра", "28 декабря", "28.12", "28 дек", "в эту пятницу", "28 числа", "через 2 дня"])
def test_date_from_text_is_kept(monkeypatch, when):
    _llm(monkeypatch)
    assert intake.process(f"8 т муки из Шымкента в Караганду {when}", [], date(2026, 12, 23))["fields"]["date"] == "2026-12-24"


def test_city_with_typographic_hyphen(monkeypatch):
    _llm(monkeypatch, destination="Усть\u2011Каменогорск")
    out = intake.process("8 т муки из Шымкента в Усть-Каменогорск завтра", [], date(2026, 12, 23))
    assert out["fields"]["destination"] == "Усть-Каменогорск" and out["km"]


def test_limit_blocks_new_requests(client):
    with db._Session() as s:
        s.get(db.Company, 1).plan, s.get(db.Company, 1).used = "start", 50
        s.commit()
    r = client.post("/api/requests", headers=login(client, "client"), json={"text": "5 т из Алматы в Тараз завтра"})
    assert r.status_code == 402


class FakeAnthropic:
    """Stands in for anthropic.Anthropic; returns queued responses in order."""
    responses = []
    calls = []

    def __init__(self, *a, **k):
        self.messages = self

    def create(self, **kwargs):
        FakeAnthropic.calls.append(kwargs)
        return FakeAnthropic.responses.pop(0)


def text_response(text, stop="end_turn"):
    return SimpleNamespace(stop_reason=stop, stop_details=None, content=[SimpleNamespace(type="text", text=text)])


def test_llm_extraction_used_and_capped_by_completeness(client, monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "llm")
    monkeypatch.setattr(intake.anthropic, "Anthropic", FakeAnthropic)
    FakeAnthropic.calls = []
    FakeAnthropic.responses = [text_response(json.dumps({
        "origin": "Шымкент", "destination": "Тараз", "weight_t": 12, "date": "2026-11-28", "deadline": False,
        "vehicle_type": "Тентованная фура, 20 т", "unload_address": None, "cargo": "цемент",
        "confidence": 70, "missing": ["адрес"], "comment": "Адрес выгрузки указан как «у рынка»."}))]
    req = client.post("/api/requests", headers=login(client, "client"),
                      json={"text": "12 т цемента из Шымкента в Тараз 28 ноября, тент, выгрузка у рынка."}).json()["request"]
    assert req["agent_mode"].startswith("llm:")
    assert req["status"] == "review" and req["confidence"] == 70
    assert req["reason"] == "Адрес выгрузки указан как «у рынка»."
    sent = FakeAnthropic.calls[0]
    assert sent["output_config"]["format"]["type"] == "json_schema"


def test_llm_failure_falls_back_to_rules(client, monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "llm")

    class Broken(FakeAnthropic):
        def create(self, **kwargs):
            raise intake.anthropic.APIConnectionError(request=None)
    monkeypatch.setattr(intake.anthropic, "Anthropic", Broken)
    req = client.post("/api/requests", headers=login(client, "client"),
                      json={"text": "12 тонн из Алматы в Астану до 25 ноября, тент, ул. Абая, 5"}).json()["request"]
    assert req["agent_mode"] == "rules (LLM недоступна)" and req["status"] == "auto"


# ---------- manager ----------

def test_manager_fills_missing_field_and_confirms(client):
    h = login(client, "manager")
    bad = client.post("/api/requests/1051/resolve", headers=h, json={"action": "confirm"})
    assert bad.status_code == 422
    ok = client.post("/api/requests/1051/resolve", headers=h, json={"action": "confirm", "fields": {"date": "2026-12-01"}})
    assert ok.json()["status"] == "confirmed" and ok.json()["carriers"]


# ---------- support agent ----------

def test_support_rules_answer(client):
    r = client.post("/api/support", headers=login(client, "client"), json={"message": "где заявка 1042?"}).json()
    assert "в пути" in r["reply"] and r["mode"] == "rules"


def test_support_llm_uses_tools(client, monkeypatch):
    monkeypatch.setenv("AGENT_MODE", "llm")
    monkeypatch.setattr(support.anthropic, "Anthropic", FakeAnthropic)
    FakeAnthropic.calls = []
    tool_call = SimpleNamespace(type="tool_use", id="tu_1", name="get_request", input={"request_id": 1042})
    FakeAnthropic.responses = [
        SimpleNamespace(stop_reason="tool_use", stop_details=None, content=[tool_call]),
        text_response("Заявка № 1042 в пути, прибытие завтра до 18:00."),
    ]
    r = client.post("/api/support", headers=login(client, "client"), json={"message": "где мой груз 1042?"}).json()
    assert r["tools"] == [{"name": "get_request", "input": {"request_id": 1042}}]
    assert "1042" in r["reply"]
    tool_result = FakeAnthropic.calls[1]["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "tu_1" and "в пути" in tool_result["content"]


def test_support_tool_cannot_read_other_company():
    other = SimpleNamespace(id=9999, origin="A", destination="B", weight_t=1, date=None, status="auto", eta=None, reason=None)
    out = json.loads(support.run_tool("get_request", {"request_id": 1042}, [other], lambda r: None))
    assert "error" in out


# ---------- billing ----------

def test_demo_payment_changes_plan(client):
    h = login(client, "owner")
    assert client.post("/api/billing/checkout", headers=h, json={"plan": "pro"}).json()["mode"] == "demo"
    bad = client.post("/api/billing/demo-pay", headers=h, json={"plan": "pro", "card": "5555 5555 5555 4444"})
    assert bad.status_code == 422
    ok = client.post("/api/billing/demo-pay", headers=h, json={"plan": "pro", "card": "4242 4242 4242 4242"}).json()
    assert ok["company"]["plan"] == "pro" and ok["company"]["limit"] == 3000


def test_stripe_checkout_and_confirm(client, monkeypatch):
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_fake")
    from app import billing
    created = {}

    def fake_create(**params):
        created.update(params)
        return SimpleNamespace(id="cs_test_1", url="https://checkout.stripe.com/c/pay/cs_test_1")

    def fake_retrieve(sid):
        return SimpleNamespace(to_dict=lambda: {"id": sid, "status": "complete", "payment_status": "paid",
                                                "metadata": {"company_id": "1", "plan": "pro"}})
    monkeypatch.setattr(billing.stripe.checkout.Session, "create", staticmethod(fake_create))
    monkeypatch.setattr(billing.stripe.checkout.Session, "retrieve", staticmethod(fake_retrieve))
    h = login(client, "owner")
    r = client.post("/api/billing/checkout", headers=h, json={"plan": "pro"}).json()
    assert r["mode"] == "stripe" and r["url"].startswith("https://checkout.stripe.com/")
    assert created["mode"] == "subscription" and created["line_items"][0]["price_data"]["unit_amount"] == 9900
    c = client.post("/api/billing/confirm", headers=h, json={"session_id": "cs_test_1"}).json()
    assert c["status"] == "paid" and c["company"]["plan"] == "pro"
    again = client.post("/api/billing/confirm", headers=h, json={"session_id": "cs_test_1"}).json()
    assert again["status"] == "paid"


def test_live_stripe_key_is_rejected(monkeypatch):
    from app import config
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_live_123")
    with pytest.raises(RuntimeError):
        config.stripe_key()


# ---------- Groq (free provider) ----------

class FakeHttpResponse:
    def __init__(self, data, code=200, headers=None):
        self.status_code, self._data, self.text = code, data, json.dumps(data)
        self.headers = headers or {}

    def json(self):
        return self._data


def test_groq_extraction(client, monkeypatch):
    from app.agents import groq
    monkeypatch.setenv("AGENT_MODE", "auto")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake")
    sent = []

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.append(json)
        content = __import__("json").dumps({
            "origin": "Алматы", "destination": "Астана", "weight_t": 12, "date": "2026-11-25", "deadline": True,
            "vehicle_type": "Тентованная фура, 20 т", "unload_address": "ул. Абая, 5", "cargo": "стройматериалы",
            "confidence": 95, "missing": [], "comment": ""})
        return FakeHttpResponse({"choices": [{"message": {"content": content}}]})
    monkeypatch.setattr(groq.httpx, "post", fake_post)
    assert client.get("/api/status").json()["provider"] == "groq"
    req = client.post("/api/requests", headers=login(client, "client"),
                      json={"text": "12 тонн из Алматы в Астану до 25 ноября, тент, ул. Абая, 5"}).json()["request"]
    assert req["agent_mode"] == "llm:openai/gpt-oss-120b" and req["status"] == "auto"
    assert sent[0]["response_format"] == {"type": "json_object"} and sent[0]["model"] == "openai/gpt-oss-120b"


def test_groq_support_tool_loop(client, monkeypatch):
    from app.agents import groq
    monkeypatch.setenv("AGENT_MODE", "groq")
    replies = [
        {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_request", "arguments": "{\"request_id\": 1042}"}}]}}]},
        {"choices": [{"message": {"content": "Заявка № 1042 в пути."}}]},
    ]
    sent = []

    def fake_post(url, json=None, headers=None, timeout=None):
        sent.append(json)
        return FakeHttpResponse(replies.pop(0))
    monkeypatch.setattr(groq.httpx, "post", fake_post)
    r = client.post("/api/support", headers=login(client, "client"), json={"message": "где 1042?"}).json()
    assert r["reply"] == "Заявка № 1042 в пути." and r["tools"][0]["name"] == "get_request"
    tool_msg = sent[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "call_1" and "в пути" in tool_msg["content"]


def test_groq_error_falls_back_to_rules(client, monkeypatch):
    from app.agents import groq
    monkeypatch.setenv("AGENT_MODE", "groq")
    monkeypatch.setattr(groq.httpx, "post", lambda *a, **k: FakeHttpResponse({"error": "invalid key"}, 401))
    req = client.post("/api/requests", headers=login(client, "client"),
                      json={"text": "12 тонн из Алматы в Астану до 25 ноября, тент, ул. Абая, 5"}).json()["request"]
    assert req["agent_mode"] == "rules (LLM недоступна)"


# ---------- ML classifiers ----------

def test_ml_classifies_topic_and_urgency():
    from app import ml
    assert ml.classify("где мой груз по заявке 1042?")["intent"] == "status"
    assert ml.classify("груз пришёл разбитый, требую компенсацию")["intent"] == "complaint"
    assert ml.classify("отмените заявку 1055, пожалуйста")["intent"] == "cancel"
    r = ml.classify("Срочно нужна фура: 20 тонн цемента из Шымкента в Алматы")
    assert r["intent"] == "request" and r["urgent"]
    assert not ml.classify("Нужно отправить 5 т мебели из Тараза в Астану на следующей неделе")["urgent"]


def test_urgent_request_goes_first_in_queue(client):
    h = login(client, "client")
    req = client.post("/api/requests", headers=h, json={"text": "Срочно! Груз в Караганду, горит"}).json()
    assert req["request"]["urgent"] and req["ml"]["urgent"]
    queue = client.get("/api/queue", headers=login(client, "manager")).json()
    assert [q["urgent"] for q in queue] == sorted([q["urgent"] for q in queue], reverse=True)
    assert req["request"]["id"] in [q["id"] for q in queue if q["urgent"]]


def test_complaint_in_chat_goes_to_manager(client):
    r = client.post("/api/support", headers=login(client, "client"),
                    json={"message": "Груз пришёл повреждённым, коробки мокрые, кто возместит ущерб?"}).json()
    assert r["ml"]["intent"] == "complaint" and r["escalated"]
    log = client.get("/api/admin/overview", headers=login(client, "owner")).json()["log"]
    assert any("жалоба клиента (ML" in e["action"] for e in log)


def test_groq_retries_temporary_errors(monkeypatch):
    from app.agents import groq
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake")
    waits = []
    monkeypatch.setattr(groq.time, "sleep", waits.append)
    answers = [groq.httpx.ConnectError("reset"), FakeHttpResponse({"error": "busy"}, 429, {"retry-after": "2"}),
               FakeHttpResponse({"choices": [{"message": {"content": "{\"ok\": true}"}}]})]

    def fake_post(*a, **k):
        x = answers.pop(0)
        if isinstance(x, Exception):
            raise x
        return x
    monkeypatch.setattr(groq.httpx, "post", fake_post)
    assert groq.extract("system", "user", {}) == {"ok": True}
    assert waits == [0.5, 2.0]  # back-off after the network error, then the server's Retry-After


def test_groq_gives_up_after_retries(monkeypatch):
    from app.agents import groq
    monkeypatch.setattr(groq.time, "sleep", lambda s: None)
    calls = []
    monkeypatch.setattr(groq.httpx, "post", lambda *a, **k: calls.append(1) or FakeHttpResponse({"error": "down"}, 503))
    with pytest.raises(groq.GroqError):
        groq.extract("system", "user", {})
    assert len(calls) == groq.RETRIES + 1


# ---------- tricky request phrasings (rule-based fallback) ----------

TODAY = date(2026, 12, 3)


@pytest.mark.parametrize("text, expected", [
    ("Нужно 1,5 тонны из Павлодара в Семей 10.12.2026", {"origin": "Павлодар", "destination": "Семей", "weight_t": 1.5, "date": "2026-12-10"}),
    ("5т кирпича Тараз → Шымкент послезавтра", {"origin": "Тараз", "destination": "Шымкент", "weight_t": 5, "date": "2026-12-05"}),
    ("Отправка в Астану из Караганды, 750 кг, 15 декабря", {"origin": "Караганда", "destination": "Астана", "weight_t": 0.75, "date": "2026-12-15"}),
    ("Перевезти 3 тонны из Актау до Атырау 01.01", {"origin": "Актау", "destination": "Атырау", "date": "2027-01-01"}),
    ("из Усть-Каменогорска в Алматы 20 т, тент", {"origin": "Усть-Каменогорск", "vehicle_type": "Тентованная фура, 20 т"}),
    ("Груз 2000 кг из Кызылорды в Туркестан завтра", {"weight_t": 2, "date": "2026-12-04"}),
    ("из астаны в алматы 8 т 31 декабря улица Абая 10", {"origin": "Астана", "destination": "Алматы", "unload_address": "улица Абая 10"}),
])
def test_rules_tricky_phrasings(text, expected):
    f = rules.extract(text, TODAY)
    assert {k: f[k] for k in expected} == expected


@pytest.mark.parametrize("text, vehicle", [
    ("Мука 12 тонн, Костанай - Петропавловск. Рефрижератор не нужен, бортовая.", "Бортовая платформа"),
    ("без рефрижератора, тент 20т", "Тентованная фура, 20 т"),
    ("реф не надо", None),
    ("нужен рефрижератор на 3 т", "Рефрижератор"),
    ("заморозка 5 т", "Рефрижератор"),
    ("Нужна газель по Алматы, 900кг", "Газель, 1,5 т"),
])
def test_rules_vehicle_and_negation(text, vehicle):
    assert rules.extract(text, TODAY)["vehicle_type"] == vehicle


# ---------- knowledge base ----------

def test_knowledge_base_is_seeded_and_used(client, monkeypatch):
    with db._Session() as s:
        entries = s.scalars(db.select(db.FaqEntry).where(db.FaqEntry.company_id == 1)).all()
        assert len(entries) == len(support.FAQ)
        next(e for e in entries if e.title == "Страхование груза").text = "Груз застрахован на сумму до 25 млн тенге."
        s.commit()
    from app.agents import groq
    monkeypatch.setenv("AGENT_MODE", "groq")
    replies = [
        {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "search_faq", "arguments": "{\"query\": \"страховка груза\"}"}}]}}]},
        {"choices": [{"message": {"content": "До 25 млн тенге."}}]},
    ]
    sent = []
    monkeypatch.setattr(groq.httpx, "post", lambda url, json=None, **k: sent.append(json) or FakeHttpResponse(replies.pop(0)))
    r = client.post("/api/support", headers=login(client, "client"), json={"message": "Сколько стоит страховка груза?"}).json()
    assert r["reply"] == "До 25 млн тенге."
    assert "25 млн" in sent[1]["messages"][-1]["content"]  # the agent read the edited database entry, not the code default


def test_head_edits_knowledge_base(client):
    h = login(client, "owner")
    assert client.get("/api/faq", headers=login(client, "client")).status_code == 403
    entries = client.get("/api/faq", headers=h).json()
    assert len(entries) == len(support.FAQ)
    new = client.post("/api/faq", headers=h, json={"title": "Негабаритный груз", "text": "Перевозим негабарит до 4 м по ширине с сопровождением."}).json()
    upd = client.put(f"/api/faq/{new['id']}", headers=h, json={"title": "Негабаритный груз", "text": "Негабарит до 5 м по ширине, с сопровождением."}).json()
    assert upd["text"].startswith("Негабарит до 5 м")
    assert client.post("/api/faq", headers=h, json={"title": "x", "text": "y"}).status_code == 422
    assert client.delete(f"/api/faq/{new['id']}", headers=h).json() == {"ok": True}
    assert client.delete(f"/api/faq/{new['id']}", headers=h).status_code == 404
    log = client.get("/api/admin/overview", headers=h).json()["log"]
    assert any("добавлен ответ «Негабаритный груз»" in e["action"] for e in log)


# ---------- support agent cancels a request ----------

def _req(id_, status):
    return SimpleNamespace(id=id_, status=status, origin="A", destination="B", weight_t=1, date=None, eta=None, reason=None)


def test_cancel_tool_rules():
    done = []
    reqs = [_req(1056, "auto"), _req(1042, "transit")]
    run = lambda args: json.loads(support.run_tool("cancel_request", args, reqs, lambda r: None, None, done.append))
    assert "подтверждение" in run({"request_id": 1056, "confirmed": False})["error"]
    assert "нельзя" in run({"request_id": 1042, "confirmed": True})["error"]
    assert "не найдена" in run({"request_id": 9999, "confirmed": True})["error"]
    assert done == []
    assert run({"request_id": 1056, "confirmed": True})["ok"] and [r.id for r in done] == [1056]


def test_support_agent_cancels_after_confirmation(client, monkeypatch):
    from app.agents import groq
    h = login(client, "client")
    rid = client.post("/api/requests", headers=h, json={"text": "12 тонн из Алматы в Астану до 25 ноября, тент, ул. Абая, 5"}).json()["request"]["id"]
    monkeypatch.setenv("AGENT_MODE", "groq")
    replies = [
        {"choices": [{"message": {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "cancel_request", "arguments": json.dumps({"request_id": rid, "confirmed": True})}}]}}]},
        {"choices": [{"message": {"content": f"Заявка № {rid} отменена."}}]},
    ]
    monkeypatch.setattr(groq.httpx, "post", lambda *a, **k: FakeHttpResponse(replies.pop(0)))
    history = [{"role": "user", "content": f"Отмените заявку {rid}"}, {"role": "assistant", "content": f"Отменить заявку № {rid}? Ответьте «да»."}]
    r = client.post("/api/support", headers=h, json={"message": "да, отменить", "history": history}).json()
    assert r["tools"][0]["name"] == "cancel_request"
    mine = {x["id"]: x["status"] for x in client.get("/api/requests", headers=h).json()}
    assert mine[rid] == "cancelled"


# ---------- manager returns a request with a note ----------

def test_return_requires_note_and_client_sees_it(client):
    m = login(client, "manager")
    assert client.post("/api/requests/1055/resolve", headers=m, json={"action": "return"}).status_code == 422
    r = client.post("/api/requests/1055/resolve", headers=m, json={"action": "return", "note": "Укажите улицу и дом выгрузки"}).json()
    assert r["status"] == "returned" and r["manager_note"] == "Укажите улицу и дом выгрузки"
    c = login(client, "client")
    mine = {x["id"]: x for x in client.get("/api/requests", headers=c).json()}
    assert mine[1055]["manager_note"] == "Укажите улицу и дом выгрузки"
    reply = client.post("/api/support", headers=c, json={"message": "что с заявкой 1055?"}).json()["reply"]
    assert "Укажите улицу и дом выгрузки" in reply


def test_transit_days_from_distance(client):
    from app.agents.geo import transit_days
    assert (transit_days(None), transit_days(150), transit_days(600), transit_days(1186)) == (None, 1, 1, 2)
    req = client.post("/api/requests", headers=login(client, "client"),
                      json={"text": "12 тонн из Алматы в Астану до 25 ноября, тент, ул. Абая, 5"}).json()["request"]
    assert req["days"] == 2


def test_log_csv_owner_only(client):
    assert client.get("/api/admin/log.csv", headers=login(client, "manager")).status_code == 403
    r = client.get("/api/admin/log.csv", headers=login(client, "owner"))
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    lines = r.content.decode("utf-8-sig").strip().splitlines()
    assert lines[0] == "Время;Кто;Действие;Уверенность;Результат"
    assert len(lines) > 1


def test_client_cancels_from_card(client):
    h = login(client, "client")
    rid = client.post("/api/requests", headers=h, json={"text": "12 тонн из Алматы в Астану до 25 ноября, тент, ул. Абая, 5"}).json()["request"]["id"]
    assert client.post(f"/api/requests/{rid}/cancel", headers=login(client, "manager")).status_code == 403
    r = client.post(f"/api/requests/{rid}/cancel", headers=h)
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert client.post(f"/api/requests/{rid}/cancel", headers=h).status_code == 409
    assert client.post("/api/requests/99999/cancel", headers=h).status_code == 404
    log = client.get("/api/admin/overview", headers=login(client, "owner")).json()["log"]
    assert any(f"№ {rid} отменена клиентом" in e["action"] for e in log)
