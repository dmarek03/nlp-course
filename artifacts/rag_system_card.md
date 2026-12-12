# Karta systemu RAG (polski korpus kontrolny)

Źródło: notebook `009_RAG_Engineering.ipynb` (Laboratorium 9). Konfiguracja: `artifacts/final_rag_config.json`.

System odpowiada po polsku na pytania wyłącznie na podstawie pobranych fragmentów korpusu, podaje cytowania (`chunk_id`) albo odmawia odpowiedzi.

## Korpus i podział DEV/TEST

- **Korpus:** 8 krótkich dokumentów po polsku (48–67 słów).
- **Pytania:** 32, z ręcznie określonymi `answer_terms` i `gold_docs`.

| split | answerable | unanswerable | razem |
|---|---:|---:|---:|
| DEV | 9 | 3 | 12 |
| TEST | 15 | 5 | 20 |

DEV służył do wyboru chunkingu. TEST jest uruchamiany raz, a jego wyniki będą analizowane w laboratorium 10.

## Chunking

Podział po słowach, osobno w każdym dokumencie. Porównano 20 słów (32 chunki) i 40 słów (16 chunków), w obu przypadkach z overlapem 5 słów. `chunk_id` ma postać `<doc_id>#<numer>`.

## Retriever

Dense retrieval: `intfloat/multilingual-e5-small`, prefiksy `query: ` i `passage: `, embeddingi normalizowane, cosinus, bez BM25, RRF i rerankera. `top_k = 3` (ustawienie tego laboratorium; w laboratorium 8 wybrano `top_k = 5`).

## Generator

`gemma3:4b` (Q4_K_M) przez Ollamę, `temperature = 0`, `num_ctx = 4096`, `format = "json"`. W laboratorium 6 najwyższą jakość klasyfikacji miał wariant `gemma3:4b-it-q8_0`; tutaj użyto mniejszego, a obu wariantów nie porównano w zadaniu RAG.

## Prompt i format odpowiedzi

Prompt systemowy nakazuje korzystać tylko z kontekstu, nie używać wiedzy spoza niego i cytować wyłącznie przekazane fragmenty. Pełna treść jest w `final_rag_config.json`. Każdy chunk w kontekście jest poprzedzony swoim `chunk_id`.

```json
{"answer": "<tekst>", "citations": ["<chunk_id>"], "abstain": false}
```

Walidacja sprawdza osobno poprawność JSON (`json_valid`), pola i typy (`schema_valid`) oraz spójność `abstain` z `citations` (`consistent`).

## Polityka cytowań i abstencji

- **Cytowania:** odpowiedź bez abstencji zawiera co najmniej jeden `chunk_id`. Sprawdzane są: istnienie w indeksie, obecność w kontekście i pochodzenie z dokumentu referencyjnego (co najmniej jeden cytat).
- **Abstencja:** gdy kontekst nie zawiera odpowiedzi, `abstain = true`, `answer = "NIE WIEM"`, `citations = []`. Nie stosuje się progu podobieństwa; decyzję podejmuje model.

## Wyniki na DEV

| metryka | chunk_20 | chunk_40 |
|---|---:|---:|
| doc_hit@3 | 9/9 | 9/9 |
| term_correct | 9/9 | 9/9 |
| json_valid | 12/12 | 12/12 |
| schema_valid | 12/12 | 12/12 |
| consistent | 12/12 | 12/12 |
| citation_exists | 9/9 | 10/10 |
| citation_in_context | 9/9 | 10/10 |
| citation_source_hit | 9/9 | 9/9 |
| poprawna abstencja | 3/3 | 2/3 |
| over-abstention | 0/9 | 0/9 |
| coverage | 9/12 | 10/12 |

## Koszty

| średnio na pytanie | chunk_20 | chunk_40 |
|---|---:|---:|
| tokeny promptu | 339 | 411 |
| retrieval [s] | 0,0163 | 0,0150 |
| generacja [s] | 0,61 | 0,69 |

Czasy pochodzą z jednego uruchomienia i nie obejmują ładowania modeli ani budowy indeksu.

## Dominujące typy błędów

Na DEV wystąpił jeden błąd, więc nie można mówić o dominującym wzorcu.

- **`ABSTENTION` (`chunk_40`, Q28):** na pytanie o termin zakończenia drugiej fazy ORION model opisał jej zakres. Oparł się na podobnym, ale niewłaściwym fragmencie (`DOC_ORION#000`).

Z ręcznego przeglądu (poza metrykami): w `chunk_20`, Q07 odpowiedź ma zniekształconą końcówkę, a w `chunk_40`, Q10 jeden z cytatów (`DOC_ORION#001`) wymaga sprawdzenia.

## Zastosowanie

Prototyp dydaktyczny: pytania i odpowiedzi nad małym, lokalnym korpusem po polsku, z możliwością sprawdzenia źródła przez człowieka. Nie nadaje się do decyzji, w których błędna odpowiedź ma istotne skutki.

## Ograniczenia

- Korpus ma 8 dokumentów, więc `doc_hit@3` jest łatwym testem; wyniki nie przenoszą się na większe zbiory.
- DEV ma tylko 12 pytań, a konfiguracje różnią się decyzją na jednym z nich.
- `term_correct` sprawdza obecność ciągów znaków, a nie poprawność całej odpowiedzi.
- Walidacja cytowań nie sprawdza, czy fragment wspiera odpowiedź ani czy wszystkie cytaty są potrzebne.
- Abstencja zależy wyłącznie od modelu i może zawieść przy fragmentach podobnych tematycznie.

## Finalna konfiguracja

| ustawienie | wartość |
|---|---|
| chunking | 20 słów, overlap 5 |
| retriever | dense, `multilingual-e5-small` |
| `top_k` | 3 |
| generator | `gemma3:4b` |
| `temperature` / `num_ctx` | 0 / 4096 |

**Uzasadnienie:** `chunk_20` ma tę samą skuteczność na pytaniach answerable co `chunk_40`, jedną poprawną abstencję więcej i tańszy prompt. Jest to wybór wstępny, oparty na małej próbie.
