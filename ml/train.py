"""Train and evaluate the LogiAgent message classifiers, write ml/report.md and save the model.

Run from the repository root:  backend/.venv/bin/python ml/train.py
"""
from collections import Counter
from datetime import date
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import intents as m

ML_DIR = Path(__file__).resolve().parent
MODEL_PATH = ML_DIR / "models" / "logiagent_ml.joblib"


def evaluate():
    train, test = m.generate()
    X = [t for t, _, _ in train]
    intent_model = m.build_pipeline(C=6).fit(X, [i for _, i, _ in train])
    urgent_model = m.build_pipeline(C=3).fit(X, [u for _, _, u in train])

    def score(rows, name):
        texts = [t for t, _, _ in rows]
        yi, yu = [i for _, i, _ in rows], [u for _, _, u in rows]
        pi, pu = intent_model.predict(texts), urgent_model.predict(texts)
        return {
            "name": name, "n": len(rows), "texts": texts, "yi": yi, "pi": list(pi), "yu": yu, "pu": list(pu),
            "acc": accuracy_score(yi, pi), "f1": f1_score(yi, pi, average="macro"),
            "uacc": accuracy_score(yu, pu), "uf1": f1_score(yu, pu),
        }

    manual = [(t, i, u) for t, i, u in m.MANUAL]
    return train, test, score(test, "test"), score(manual, "manual"), intent_model


def write_report(train, test, s_test, s_manual, model):
    labels = list(m.INTENTS)
    names = [m.INTENTS[k] for k in labels]
    cm = confusion_matrix(s_manual["yi"], s_manual["pi"], labels=labels)
    rep = classification_report(s_test["yi"], s_test["pi"], labels=labels, target_names=names, digits=2, zero_division=0)
    errors = [(t, m.INTENTS[y], m.INTENTS[p]) for t, y, p in zip(s_manual["texts"], s_manual["yi"], s_manual["pi"]) if y != p]
    counts = Counter(i for _, i, _ in train)
    lines = [
        "# ML: классификаторы сообщений LogiAgent",
        "",
        f"Отчёт создан {date.today():%d.%m.%Y} скриптом `ml/train.py`.",
        "",
        "## Что делают модели",
        "",
        "- **Тема сообщения** (6 классов): " + ", ".join(names) + ".",
        "- **Срочность** (да / нет): есть ли в сообщении признаки спешки.",
        "",
        "Модель: TF-IDF по символьным n-граммам (2–5) + логистическая регрессия (scikit-learn). "
        "Символьные n-граммы устойчивы к окончаниям русских слов и опечаткам. Предсказание занимает миллисекунды и не требует API-ключа.",
        "",
        "Сравнивали с вариантом «символьные + словесные n-граммы»: на тесте он не лучше по теме (75% против 76%) и заметно хуже по срочности (F1 0,20 против 0,46), поэтому оставили только символьные.",
        "",
        "## Данные",
        "",
        f"Синтетические сообщения по шаблонам: обучение — {len(train)}, тест — {len(test)}. "
        "Шаблоны каждого класса и фразы срочности разделены между обучением и тестом, поэтому в тесте только формулировки, которых модель не видела. "
        f"Отдельно — {s_manual['n']} сообщений, написанных вручную, без шаблонов.",
        "",
        "Примеров на класс в обучении: " + ", ".join(f"{m.INTENTS[k]} — {counts[k]}" for k in labels) + ".",
        "",
        "## Результаты",
        "",
        "| Набор | Сообщений | Тема: accuracy | Тема: macro-F1 | Срочность: accuracy | Срочность: F1 |",
        "|---|---|---|---|---|---|",
    ]
    for s in (s_test, s_manual):
        title = "Тест (невиданные шаблоны)" if s["name"] == "test" else "Ручной набор"
        lines.append(f"| {title} | {s['n']} | {s['acc']:.0%} | {s['f1']:.2f} | {s['uacc']:.0%} | {s['uf1']:.2f} |")
    lines += [
        "",
        "### По классам (тест)",
        "",
        "```",
        rep.rstrip(),
        "```",
        "",
        "### Матрица ошибок (ручной набор)",
        "",
        "Строки — правильный класс, столбцы — предсказанный.",
        "",
        "| | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for name, row in zip(names, cm):
        lines.append(f"| **{name}** | " + " | ".join(str(v) for v in row) + " |")
    lines += ["", "### Ошибки на ручном наборе", ""]
    lines += [f"- «{t}» — правильно: {y}, модель: {p}" for t, y, p in errors] or ["Ошибок нет."]
    lines += [
        "",
        "## Ограничения",
        "",
        "- Данные синтетические: на реальных сообщениях клиентов качество нужно перепроверить и дообучить модель.",
        "- Ручной набор маленький, поэтому его цифры — ориентир, а не точная оценка.",
        "",
        "## Как используется в системе",
        "",
        "- Срочные заявки помечаются и поднимаются наверх в очереди менеджера.",
        "- Тема вопроса в чате пишется в журнал; жалобы сразу передаются менеджеру.",
        "- Если в форму заявки написали не заявку, а, например, вопрос о статусе, клиент видит подсказку.",
    ]
    (ML_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    train, test, s_test, s_manual, model = evaluate()
    for s in (s_test, s_manual):
        print(f"{s['name']:>7}: n={s['n']:4}  intent acc={s['acc']:.3f} macroF1={s['f1']:.3f}  urgent acc={s['uacc']:.3f} F1={s['uf1']:.3f}")
    write_report(train, test, s_test, s_manual, model)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(m.train(), MODEL_PATH)
    print("report:", ML_DIR / "report.md")
    print("model:", MODEL_PATH)
