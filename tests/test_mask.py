import pytest

from evals.run import load, score
from pii import numbers
from pii.mask import Masker, StreamRestorer
from pii.names import by_both, nominative


@pytest.mark.parametrize(
    "text, kind",
    [
        ("+7 (903) 123-45-67", "PHONE"),
        ("89031234567", "PHONE"),
        ("+375 29 123-45-67", "PHONE"),
        ("ivan.petrov+tour@mail.example.ru", "EMAIL"),
        ("4111 1111 1111 1111", "CARD"),
        ("112-233-445 95", "SNILS"),
        ("7718620740", "INN"),
    ],
)
def test_numbers_are_found(text, kind):
    assert numbers.find(f"вот: {text}, спасибо") == [(5, 5 + len(text), kind)]


@pytest.mark.parametrize(
    "text", ["заказ 1234567890", "4111 1111 1111 1112", "112-233-445 96", "итого 45 000 000", "рейс SU 1234", "2026-12-31"]
)
def test_ordinary_numbers_stay(text):
    assert numbers.find(text) == []


def test_passport_needs_the_word():
    assert numbers.find("4509 123456") == []
    assert numbers.find("Паспорт серия 4509 № 123456")[0][2] == "PASSPORT"


def test_same_person_in_another_case_has_one_label():
    m = Masker()
    text = m.mask("Сергею Иванову отказали. Сергей Иванов недоволен, тел. 89031234567 или +7 903 123-45-67")
    assert text == "[PERSON_1] отказали. [PERSON_1] недоволен, тел. [PHONE_1] или [PHONE_1]"
    assert m.restore("Уважаемый [PERSON_1]!") == "Уважаемый Сергей Иванов!"


@pytest.mark.parametrize(
    "name, result",
    [
        ("Гульнаре Ахметовой", "Гульнара Ахметова"),
        ("Льву Николаевичу", "Лев Николаевич"),
        ("Дмитрия Шевченко", "Дмитрий Шевченко"),
        ("Иванов И.И.", "Иванов И.И."),
    ],
)
def test_nominative(name, result):
    assert nominative(name) == result


def test_unknown_label_is_left_alone():
    assert Masker().restore("[PERSON_7] и [что-то]") == "[PERSON_7] и [что-то]"


def test_label_split_between_chunks():
    m = Masker()
    m.mask("Гульнара Ахметова")
    for size in range(1, 12):
        text = "Здравствуйте, [PERSON_1]! Список: [1, 2], [сноска"
        s = StreamRestorer(m)
        out = "".join(s.feed(text[i : i + size]) for i in range(0, len(text), size)) + s.finish()
        assert out == "Здравствуйте, Гульнара Ахметова! Список: [1, 2], [сноска"


def test_quality_does_not_drop():
    hidden, total, extra = score(load()["test"], by_both)
    assert hidden >= 22 and total == 25 and extra <= 4
