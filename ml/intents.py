"""Message classifiers for LogiAgent: topic (intent) and urgency of a client message.

Classic ML on purpose: TF-IDF over character n-grams + logistic regression. It is fast (milliseconds),
needs no API key and copes with Russian word endings and typos. The LLM agents do the hard part
(extracting fields, answering); these models decide where a message goes and how urgent it is.

Data is synthetic: templates with slots. To get an honest score, the templates of every class are split
into train and test, so the test set contains phrasings the model has never seen. A separate set of
hand-written messages (MANUAL) is used as a second, independent check.
"""
import random

INTENTS = {
    "request": "Заявка на перевозку",
    "status": "Статус груза",
    "docs": "Документы",
    "payment": "Оплата и цены",
    "complaint": "Жалоба",
    "cancel": "Отмена или изменение",
}

CITIES = ["Алматы", "Астану", "Шымкент", "Караганду", "Актобе", "Атырау", "Павлодар", "Костанай", "Тараз",
          "Семей", "Актау", "Кызылорду", "Уральск", "Петропавловск", "Туркестан", "Усть-Каменогорск"]
FROM = ["из Алматы", "из Астаны", "из Шымкента", "из Караганды", "из Актобе", "из Атырау", "из Павлодара",
        "из Костаная", "из Тараза", "из Семея", "из Актау", "из Уральска"]
CARGO = ["стройматериалов", "цемента", "мебели", "продуктов", "замороженной рыбы", "оборудования", "муки",
         "металлопроката", "бытовой техники", "удобрений", "кирпича", "одежды", "запчастей", "бумаги"]
WEIGHTS = ["2 т", "3 тонны", "5 т", "8 тонн", "12 т", "20 тонн", "800 кг", "1,5 т", "10 тонн", "15 т"]
DATES = ["до 25 ноября", "на пятницу", "завтра", "на понедельник", "2 декабря", "к 10 числу", "на следующей неделе"]
VEHICLES = ["фура с тентом", "рефрижератор", "газель", "бортовая машина", "контейнеровоз", "изотерм"]
GREET = ["", "", "Здравствуйте! ", "Добрый день, ", "Привет, ", "Салем! ", "Доброе утро. "]
TAIL = ["", "", " Спасибо.", " Заранее спасибо!", " Жду ответа.", " Пожалуйста.", ")"]

TEMPLATES = {
    "request": [
        "Нужно отправить {w} {cargo} {frm} в {to} {date}",
        "Заберите {w} {cargo} {frm}, доставка в {to} {date}",
        "Требуется {veh} под {w} {cargo}, маршрут {frm} в {to}",
        "Есть груз {cargo}, {w}, {frm} в {to}, загрузка {date}",
        "Хотим перевезти {cargo} {frm} в {to}, вес около {w}",
        "Нужна машина {date}: {w} {cargo} {frm} до {to}",
        "Подскажите, сможете отвезти {w} {cargo} в {to}? Забирать {frm}",
        "Оформите перевозку {cargo} {frm} в {to}, {w}, нужен {veh}",
        "Ищем перевозчика: {frm} в {to}, {w} {cargo}",
        "Надо доставить {cargo} в {to} {date}, отгрузка {frm}",
        "Сколько будет стоить и когда сможете забрать {w} {cargo} {frm} в {to}?",
        "Заказ на перевозку: {cargo}, {w}, {frm} → {to}, {veh}",
        "Можно машину под {cargo}? {frm} в {to}, {date}",
    ],
    "status": [
        "Где мой груз по заявке {id}?",
        "Подскажите статус заявки {id}",
        "Машина по заказу {id} уже выехала?",
        "Когда приедет груз в {to}? Номер {id}",
        "Где сейчас машина с нашим грузом?",
        "Доставили уже заявку {id} или нет?",
        "Какой статус у перевозки {frm} в {to}?",
        "Хочу узнать, где находится груз {id}",
        "Во сколько будет машина на выгрузке по {id}?",
        "Отследить заявку {id} можно?",
        "Груз в пути? Номер {id}",
        "Ничего не слышно по заявке {id}, что с ней?",
    ],
    "docs": [
        "Какие документы нужны для перевозки {cargo}?",
        "Пришлите накладную по заявке {id}",
        "Нужна товарно-транспортная накладная на {id}",
        "Где взять доверенность на получение груза?",
        "Отправьте акт выполненных работ по {id}",
        "Нужны ли сертификаты для перевозки {cargo}?",
        "Как оформить ТТН для отправки в {to}?",
        "Пришлите, пожалуйста, договор и счёт-фактуру",
        "Какие бумаги нужны водителю на погрузке?",
        "Подготовьте закрывающие документы по заявке {id}",
        "Нужна копия накладной, потеряли оригинал",
    ],
    "payment": [
        "Сколько стоит доставка {frm} в {to}?",
        "Выставьте счёт по заявке {id}",
        "Как можно оплатить перевозку?",
        "Какая цена за тонну до {to}?",
        "Оплатили заявку {id}, проверьте поступление",
        "Можно оплатить картой или только по счёту?",
        "Почему в счёте по {id} сумма больше, чем договаривались?",
        "Есть ли скидка при регулярных отправках?",
        "Когда нужно оплатить перевозку, до или после доставки?",
        "Нужна предоплата или можно после разгрузки?",
        "Пришлите реквизиты для оплаты",
    ],
    "complaint": [
        "Груз по заявке {id} пришёл повреждённым",
        "Машина опоздала на сутки, это недопустимо",
        "Водитель грубил на выгрузке, разберитесь",
        "Уже третий раз срываете сроки, очень недовольны",
        "Часть груза пропала, не хватает двух паллет",
        "Привезли не туда, кто будет отвечать?",
        "Это ужасный сервис, никто не отвечает на звонки",
        "Требую компенсацию за испорченный {cargo}",
        "Рефрижератор не держал температуру, продукция испорчена",
        "Почему водитель не приехал? Мы весь день ждали",
        "Коробки помяты, будем писать претензию",
        "Сорвали нам отгрузку, хотим вернуть деньги",
    ],
    "cancel": [
        "Отмените заявку {id}, пожалуйста",
        "Нужно перенести загрузку по {id} на другой день",
        "Поменяйте адрес выгрузки в заявке {id}",
        "Мы передумали, отправка {frm} отменяется",
        "Измените вес в заявке {id}, будет меньше",
        "Можно сдвинуть дату доставки по {id}?",
        "Отказываемся от перевозки, груз не готов",
        "Перенесите машину на завтра, не успеваем",
        "Уберите из заявки {id} второй адрес",
        "Хотим поменять получателя по заявке {id}",
        "Снимите заявку {id}, нашли другого перевозчика",
    ],
}

URGENT = ["срочно", "очень срочно", "как можно скорее", "сегодня же", "горит", "в течение часа",
          "немедленно", "нужно прямо сейчас", "ASAP", "критично по времени", "это срочный заказ", "до вечера обязательно"]

# Hand-written messages that never came from the templates: an independent check.
MANUAL = [
    ("Добрый день! 15 тонн арматуры с Караганды в Астану, нужна машина на четверг", "request", False),
    ("нужна газель перевезти диван и шкаф по городу и потом в Тараз", "request", False),
    ("Срочно нужна фура, 20т сахара Шымкент - Алматы, загрузка сегодня", "request", True),
    ("Отправка паллет с водой в Кызылорду, 6 тонн, когда сможете?", "request", False),
    ("здравствуйте нам нужно отвезти холодильники в павлодар 2 тонны", "request", False),
    ("Реф на 10 тонн мяса, Костанай-Астана, горит, сегодня до 18:00 загрузка", "request", True),
    ("Возьмёте 4 тонны плитки из Актау в Атырау на выходных?", "request", False),
    ("Нужно забрать станок со склада в Уральске и привезти к нам в Актобе", "request", False),
    ("Где машина??? Обещали утром", "status", False),
    ("Скажите, груз уже в Астане?", "status", False),
    ("Не понимаю где наш заказ 1042, водитель не берёт трубку", "status", False),
    ("Есть информация по доставке на сегодня?", "status", False),
    ("Подскажите пожалуйста когда ожидать машину 1055", "status", False),
    ("Срочно скажите где груз, клиент ждёт на складе", "status", True),
    ("какие документы нужны чтобы отправить лекарства", "docs", False),
    ("Скиньте скан ТТН по последней отправке", "docs", False),
    ("Бухгалтерия просит акт сверки и счёт-фактуру за ноябрь", "docs", False),
    ("Нужна доверенность на водителя или достаточно паспорта?", "docs", False),
    ("Сколько будет стоить отвезти 5 тонн до Семея?", "payment", False),
    ("Счёт не пришёл, куда платить?", "payment", False),
    ("Мы оплатили вчера, деньги дошли?", "payment", False),
    ("Можно рассрочку на оплату перевозок?", "payment", False),
    ("Почему так дорого, в прошлый раз было дешевле", "payment", False),
    ("Половина коробок мокрые, кто возместит ущерб?", "complaint", False),
    ("Водитель опять опоздал, сорвали нам приёмку", "complaint", False),
    ("Безобразие, третий день не можем дозвониться до менеджера", "complaint", False),
    ("Разбили стекло при погрузке, требую разобраться немедленно", "complaint", True),
    ("Испортили товар, рыба разморожена", "complaint", False),
    ("Отмена, заявка 1051 больше не нужна", "cancel", False),
    ("Перенесите отгрузку на следующий вторник", "cancel", False),
    ("Поменяйте пожалуйста получателя, будет другое ТОО", "cancel", False),
    ("Срочно отмените машину, груз не готов!", "cancel", True),
    ("Давайте сдвинем доставку на пару дней", "cancel", False),
]


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        w=rng.choice(WEIGHTS), cargo=rng.choice(CARGO), frm=rng.choice(FROM), to=rng.choice(CITIES),
        date=rng.choice(DATES), veh=rng.choice(VEHICLES), id=str(rng.randint(1000, 1999)),
    )


def _noise(text: str, rng: random.Random) -> str:
    if rng.random() < .3:
        text = text.lower()
    if rng.random() < .25:
        text = text.replace(",", "").replace("?", "").replace(".", "")
    return text


def generate(seed: int = 7, per_template: int = 25, test_share: float = .3):
    """Returns (train, test): lists of (text, intent, urgent). Templates and urgency phrases are split so
    that the test set only contains phrasings unseen in training."""
    rng = random.Random(seed)
    urgent_train = URGENT[: int(len(URGENT) * (1 - test_share))]
    urgent_test = URGENT[len(urgent_train):]
    train, test = [], []
    for intent, templates in TEMPLATES.items():
        cut = max(1, int(round(len(templates) * (1 - test_share))))
        for part, tpls, urg in ((train, templates[:cut], urgent_train), (test, templates[cut:], urgent_test)):
            for tpl in tpls:
                for _ in range(per_template):
                    text = _fill(tpl, rng)
                    urgent = rng.random() < .3
                    if urgent:
                        phrase = rng.choice(urg)
                        text = f"{phrase.capitalize()}! {text}" if rng.random() < .5 else f"{text}, {phrase}"
                    text = rng.choice(GREET) + text + rng.choice(TAIL)
                    part.append((_noise(text, rng), intent, urgent))
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def build_pipeline(C: float):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(C=C, max_iter=3000, class_weight="balanced"),
    )


MODEL_VERSION = 1


def train(seed: int = 7):
    """Train both models on the full synthetic data (train + test parts). Returns a dict ready for joblib."""
    tr, te = generate(seed)
    data = tr + te
    texts = [t for t, _, _ in data]
    intent = build_pipeline(C=6).fit(texts, [i for _, i, _ in data])
    urgent = build_pipeline(C=3).fit(texts, [u for _, _, u in data])
    return {"version": MODEL_VERSION, "intent": intent, "urgent": urgent}
