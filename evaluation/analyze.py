"""Metrics for results_rules.json and results_llm.json -> summary.md"""
import json
import statistics as st
from pathlib import Path

from dataset import FIELDS, REQUESTS

HERE = Path(__file__).resolve().parent
T = {q["id"]: q for q in REQUESTS}
GROUPS = list(dict.fromkeys(q["group"] for q in REQUESTS))
OBLIGATORY = ["origin", "destination", "weight_t", "date"]


def metrics(rows):
    n = len(rows)
    ok = sum(sum(r["correct"].values()) for r in rows)
    m = {"n": n, "ok": ok, "total": n * len(FIELDS), "all_correct": sum(all(r["correct"].values()) for r in rows)}
    m["by_field"] = {f: sum(r["correct"][f] for r in rows) for f in FIELDS}
    m["by_group"] = {g: [sum(sum(r["correct"].values()) for r in rows if r["group"] == g), len(FIELDS) * sum(r["group"] == g for r in rows)] for g in GROUPS}
    full = {q["id"] for q in REQUESTS if all(q["truth"][f] is not None for f in OBLIGATORY)}
    m["full"], m["partial"] = len(full), n - len(full)
    m["auto_full"] = sum(r["status"] == "auto" for r in rows if r["id"] in full)
    m["auto_partial"] = [r["id"] for r in rows if r["id"] not in full and r["status"] == "auto"]
    m["auto"] = sum(r["status"] == "auto" for r in rows)
    m["auto_with_error"] = [r["id"] for r in rows if r["status"] == "auto" and not all(r["correct"].values())]
    m["invented"] = [(r["id"], f) for r in rows for f in FIELDS if T[r["id"]]["truth"][f] is None and r["got"][f] is not None]
    s = [r["seconds"] for r in rows]
    m["time"] = [round(x, 3) for x in (st.mean(s), st.median(s), min(s), max(s))]
    return m


if __name__ == "__main__":
    res = {k: json.loads((HERE / f"results_{k}.json").read_text(encoding="utf-8")) for k in ("rules", "llm_first", "llm")}
    M = {k: metrics(v) for k, v in res.items()}
    L = ["# Проверка агента заявок на 36 заявках", "", "Основной результат — первый прогон модели. Второй сделан после исправления найденных ошибок на том же наборе, поэтому он не независимый.", "",
         "| Показатель | Правила | Модель, первый прогон | Модель, после исправлений |", "|---|---|---|---|"]
    row = lambda name, f: L.append(f"| {name} | {f(M['rules'])} | {f(M['llm_first'])} | {f(M['llm'])} |")
    row("Верные поля", lambda m: f"{m['ok']} из {m['total']} ({m['ok'] / m['total']:.1%})")
    row("Заявки без единой ошибки", lambda m: f"{m['all_correct']} из {m['n']}")
    for f in FIELDS:
        row(f"Поле {f}", lambda m: f"{m['by_field'][f]} из {m['n']}")
    for g in GROUPS:
        row(f"Группа {g}", lambda m: f"{m['by_group'][g][0]} из {m['by_group'][g][1]}")
    row("Полные заявки, прошли сами", lambda m: f"{m['auto_full']} из {m['full']}")
    row("Неполные заявки, прошли сами (опасно)", lambda m: f"{len(m['auto_partial'])} из {m['partial']} {m['auto_partial']}")
    row("Прошли сами с ошибкой", lambda m: f"{len(m['auto_with_error'])} из {m['auto']} {m['auto_with_error']}")
    row("Придуманные значения", lambda m: f"{len(m['invented'])} {m['invented']}")
    row("Время, с: среднее / медиана / мин / макс", lambda m: " / ".join(map(str, m["time"])))
    (HERE / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    for k in res:
        print("==", k)
        for r in res[k]:
            for f, c in r["correct"].items():
                if not c:
                    print(r["id"], r["group"], f, "| key:", T[r["id"]]["truth"][f], "| got:", r["got"][f], "|", r["status"], r["confidence"], "|", T[r["id"]]["text"][:70])
