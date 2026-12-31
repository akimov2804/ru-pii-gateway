# ru-pii-gateway

[На русском](README.ru.md)

A proxy that hides personal data in Russian text before it reaches a language model and puts it back in the answer. It speaks the OpenAI protocol, so an application only has to change the base URL.

```
Клиенту Сергею Иванову, тел. 89031234567, отказали   ->   Клиенту [PERSON_1], тел. [PHONE_1], отказали
Уважаемый [PERSON_1]!                                ->   Уважаемый Сергей Иванов!
```

It covers names, phones, emails, bank cards, passports, INN (tax id) and SNILS (social insurance number).

## Why names are the hard part

Russian names change with case, half of them are also ordinary words (Вера is Vera and faith, Роман is Roman and a novel), and in call transcripts they come without capitals. I compared three ways to find them on 80 sentences:

| Method | Hidden, tuning half | Hidden, test half | False alarms, both halves |
|---|---|---|---|
| Dictionary and case agreement (pymorphy3) | 19 of 22 | 22 of 25 | 6 |
| Neural tagger (Natasha) | 17 of 22 | 18 of 25 | 9 |
| Both, used by default | **21 of 22** | **22 of 25** | 9 |

The tagger is trained on news and misses names in lower case. The dictionary finds them but knows nothing about rare surnames. A missed name is worse than an extra label, so the default is both. The rules were tuned on the first half only. The set is small and I wrote it myself: enough to compare the methods, not to promise a percentage on your data.

**Some names will still get through.** It lowers the risk, it does not make the text anonymous.

## Running it

```bash
pip install -r requirements.txt
UPSTREAM_URL=https://api.openai.com/v1 UPSTREAM_KEY=... uvicorn pii.gateway:app --port 8080
```

```python
client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused")
```

Without `UPSTREAM_URL` it expects Ollama on the same machine. `NAMES=dictionary` turns the tagger off. A 3,000-character text takes about 30 ms with the dictionary and 55 ms with both.

As a library:

```python
from pii.mask import Masker

masker = Masker()
safe = masker.mask(text)
answer = masker.restore(ask_model(safe))
```

## Details

- **One person, one label.** «Сергею Иванову» and «Сергей Иванов» become the same `[PERSON_1]`, so the model does not lose track of who is who.
- **Checksums** for cards, INN and SNILS, so order numbers stay as they are.
- **Streaming.** A label can be split between chunks, `[PER` and `SON_1]`, so the tail waits for the next chunk.
- **Tool calls** get real values back, and the JSON stays valid.
- **Unknown fields and images are not forwarded**: something the gateway cannot check may contain personal data.
- Labels live in memory for one request. Nothing is logged or stored.

## Limitations

- Restored names are always in the nominative case, so the grammar of an answer may be slightly off.
- «Сергей Иванов» and «Сергей» get different labels.
- Addresses and birth dates are not covered.
- Tool descriptions are forwarded unchanged.
- The gateway has no authentication, keep it inside your network.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
python -m evals.run -v
```
