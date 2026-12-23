# Finalna karta systemu RAG (polski korpus kontrolny)

Źródło: notebooki `009_RAG_Engineering.ipynb` (laboratorium 9) i `010_RAG_Evaluation_Final_NLP_System.ipynb` (laboratorium 10). Konfiguracja: `artifacts/final_rag_config.json`. Wyniki na TEST: `artifacts/final_rag_results.parquet`.

System odpowiada po polsku na pytania wyłącznie na podstawie pobranych fragmentów korpusu, podaje cytowania (`chunk_id`) albo odmawia odpowiedzi.

## Korpus i podział DEV/TEST

- **Korpus:** 8 krótkich dokumentów po polsku (48–67 słów).
- **Pytania:** 32, z ręcznie określonymi `answer_terms` i `gold_docs`.

| split | answerable | unanswerable | razem |
|---|---:|---:|---:|
| DEV | 9 | 3 | 12 |
| TEST | 15 | 5 | 20 |

DEV służył do wyboru chunkingu. TEST uruchomiono jednorazowo na zamrożonej konfiguracji i ocenono w laboratorium 10 (sekcje „Ewaluacja na TEST” poniżej).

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

## Wyniki na DEV (laboratorium 9)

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

## Koszty na DEV (laboratorium 9)

| średnio na pytanie | chunk_20 | chunk_40 |
|---|---:|---:|
| tokeny promptu | 339 | 411 |
| retrieval [s] | 0,0163 | 0,0150 |
| generacja [s] | 0,61 | 0,69 |

Czasy pochodzą z jednego uruchomienia i nie obejmują ładowania modeli ani budowy indeksu.

## Dominujące typy błędów na DEV (laboratorium 9)

Na DEV wystąpił jeden błąd, więc nie można mówić o dominującym wzorcu.

- **`ABSTENTION` (`chunk_40`, Q28):** na pytanie o termin zakończenia drugiej fazy ORION model opisał jej zakres. Oparł się na podobnym, ale niewłaściwym fragmencie (`DOC_ORION#000`).

Z ręcznego przeglądu (poza metrykami): w `chunk_20`, Q07 odpowiedź ma zniekształconą końcówkę, a w `chunk_40`, Q10 jeden z cytatów (`DOC_ORION#001`) wymaga sprawdzenia.

## Ewaluacja na TEST (laboratorium 10)

### Dane ewaluacyjne TEST

20 pytań (15 answerable, 5 unanswerable) zadanych jednokrotnie zamrożonej konfiguracji. Audyt danych nie wykrył problemów: unikalne `question_id`, wyłącznie TEST, komplet kolumn i wartości, `json_valid` i `schema_valid` = 20/20, w każdym wierszu dokładnie `top_k = 3` chunki, wszystkie `retrieved_chunk_ids` i `citations` istnieją w indeksie (32 chunki). Chunki zgadzają się z konfiguracją (≤ 20 słów, overlap 5 słów, `chunk_id` = `doc_id#pozycja`), a `answer_term_recall` daje się odtworzyć z odpowiedzi.

Wielkość próby (N) zależy od metryki:

| metryki | populacja | N |
|---|---|---:|
| `doc_hit`, `doc_recall`, `term_correct`, over-abstention | pytania answerable | 15 |
| poprawna abstencja, odpowiedź mimo braku informacji | pytania unanswerable | 5 |
| `human_correct`, coverage, koszt i czas | wszystkie pytania | 20 |
| `human_complete`, `human_grounded`, `human_citation_support`, `judge_grounded`, walidacja cytowań | odpowiedzi bez abstencji | 14 |

### Retrieval

`doc_hit@3` = **14/15** i `doc_recall` = 14/15 (równe, bo w pytaniach z dwoma dokumentami referencyjnymi, Q26 i Q27, trafiły oba). Jedyne pudło to Q12 (`DOC_RAG` poza top-3). Zestawienie z oceną człowieka: źródło znalezione i odpowiedź błędna: 0; źródło nieznalezione i odpowiedź poprawna: 0; źródło nieznalezione i odpowiedź błędna: 1 (Q12). W tej próbie jedyny błąd systemu wynika więc z retrievalu, a nie z generacji.

### Ręczna ocena 20 odpowiedzi

Skala binarna, zapisana przed uruchomieniem judge'a:

| ocena | 1 oznacza |
|---|---|
| `human_correct` | nic nie przeczy korpusowi i jest główny fakt; dla pytań unanswerable: poprawna abstencja |
| `human_complete` | są wszystkie elementy odpowiedzi z korpusu (pominięty kontrast nie obniża oceny) |
| `human_grounded` | każde twierdzenie ma wsparcie w przekazanym kontekście |
| `human_citation_support` | cytowane chunki razem zawierają potrzebne informacje |

Wyniki: `correct` **19/20**, `complete` 12/14, `grounded` 13/14, `citation_support` 14/14. Jedyny błąd `correct` to Q12 (odmowa mimo odpowiedzi w korpusie). Niekompletne: Q20 (brak „albo promptu”) i Q27 (brak „liczby chunków”). Etykieta `answerable` zgadza się z oceną `should_answer` we wszystkich 20 pytaniach.

### Groundedness i jakość cytowań

- Automatyczna walidacja cytowań: `citation_exists`, `citation_in_context` i `citation_source_hit` = 14/14 (odpowiedzi bez abstencji).
- Ręcznie: `human_citation_support` 14/14, ale `human_grounded` **13/14**. Odpowiedź z co najmniej jednym niepopartym twierdzeniem: **1/14 (7%)**, czyli Q26 („pamięć potrzebną do sam model w FP16”: sklejka końcówki `DOC_MODELS#000` z niecytowanym `#002`). Poprawne cytowanie nie gwarantuje więc ugruntowania odpowiedzi.
- Zbędne cytowania (jeden z dwóch cytowanych chunków sam nie zawiera tezy): Q04 i Q08.

### Abstencja

| metryka | wynik |
|---|---:|
| poprawna abstencja (unanswerable) | 5/5 |
| odpowiedź mimo braku informacji (unanswerable) | 0/5 |
| over-abstention (answerable) | 1/15 (Q12) |
| coverage (wszystkie) | 14/20 (maksimum przy idealnej polityce: 15/20) |
| coverage (answerable) | 14/15 |

Polityka jest rozsądna, lekko ostrożna: system nie zmyślił żadnej odpowiedzi, a jedyna błędna odmowa wynika z retrievalu (wobec pobranego kontekstu była wierna). Na DEV (`chunk_20`) wynik był zgodny (3/3, over-abstention 0/9). Jedno pytanie unanswerable zmienia wynik o 20 pp, a `chunk_40` na DEV odpowiedział na pytanie Q28 mimo braku informacji.

### Zgodność `term_correct` z oceną człowieka (pytania answerable, N = 15)

| | człowiek: błędna | człowiek: poprawna |
|---|---:|---:|
| `term_correct` = 0 | 1 (Q12) | 4 (Q08, Q19, Q20, Q27) |
| `term_correct` = 1 | 0 | 10 |

Zgodność 11/15. Wszystkie cztery rozbieżności to zaniżenie oceny (dokładne formy wyrazów, np. „relewantności” zamiast „relewanc”, oraz niekompletność w Q20 i Q27). Kryterium nigdy nie zawyżyło oceny, ale na TEST pokazuje 10/15 wobec 14/15 według człowieka.

### LLM-as-a-Judge i jego zgodność z człowiekiem

Judge: `qwen3:4b` (Ollama), `temperature = 0`, `think = False`, model inny niż generator. Odpowiedzi, które nie przeszły walidacji formatu: **0/20**. Judge widzi tylko pytanie, odpowiedź i przekazany kontekst (bez korpusu i etykiety `answerable`).

| ocena | N | zgodność z człowiekiem | kappa |
|---|---:|---:|---:|
| correctness | 20 | 19/20 (95%) | 0,0 |
| groundedness | 14 | 13/14 (92,9%) | 0,0 |

Kappa = 0 wynika z braku zmienności: judge dał `1` w każdej ocenie, więc **nie wykrył żadnego błędu**, a zgodność odzwierciedla głównie to, że prawie wszystko jest poprawne. Rozbieżności: Q12 (correctness; judge nie widzi `DOC_RAG`, więc uznał odmowę za poprawną) i Q26 (groundedness; judge nie zauważył sklejonej końcówki zdania). W obu judge był łagodniejszy od człowieka. Nie jest traktowany jako prawda referencyjna.

### Niepewność metryk (bootstrap, 10 000 losowań, ziarno 42, 95% CI)

| metryka | populacja | N | wynik | CI |
|---|---|---:|---:|---|
| `doc_hit` | answerable | 15 | 14/15 | 0,80–1,00 |
| `term_correct` | answerable | 15 | 10/15 | 0,40–0,87 |
| `human_correct` | wszystkie | 20 | 19/20 | 0,85–1,00 |
| `human_grounded` | bez abstencji | 14 | 13/14 | 0,79–1,00 |
| `human_citation_support` | bez abstencji | 14 | 14/14 | 1,00–1,00 |
| poprawna abstencja | unanswerable | 5 | 5/5 | 1,00–1,00 |

Najszerszy przedział ma `term_correct` (szerokość 0,47). Przedziały `[1, 1]` nie oznaczają pewności: bootstrap nie widzi błędów, których próba nie zawiera (dolna granica Wilsona to ok. 0,78 dla 14/14 i ok. 0,57 dla 5/5).

### Dominujące błędy (6 przypadków problematycznych)

| pytanie | kategoria | opis |
|---|---|---|
| Q12 | `RETRIEVAL` | `DOC_RAG` poza top-3; odmowa wierna wobec pobranego kontekstu |
| Q20 | `CHUNKING` | brakujące „albo promptu” jest w `DOC_METRICS#004`, poza kontekstem |
| Q26 | `UNSUPPORTED_CLAIM` | sklejka „do sam model w FP16”; cytowania poprawne, odpowiedź nie w pełni ugruntowana |
| Q27 | `GENERATION` | czynnik „liczba chunków” był w kontekście (`DOC_SERVING#002`), a odpowiedź go pominęła |
| Q08 | `EVALUATOR` | system poprawny; `term_correct` zaniżył ocenę (brak „zgady”) |
| Q19 | `EVALUATOR` | system poprawny; `term_correct` zaniżył ocenę („relewantności” wobec „relewanc”) |

Cztery przypadki dotyczą systemu, dwa pomiaru. Najczęściej powtarzający się błąd systemu to cięcie informacji na granicy chunku: Q07 na DEV oraz Q20 i Q26 na TEST. Żaden z nich nie został wykryty przez `term_correct` ani przez judge'a. Na DEV była jedna pozycja (Q28 na `chunk_40`).

### Koszt (TEST, 20 pytań)

| średnio na pytanie | wartość |
|---|---:|
| tokeny promptu | 344 (maks. 361) |
| retrieval [s] | 0,026 (mediana 0,015) |
| generacja [s] | 0,60 (0,68 z odpowiedzią, 0,41 przy abstencji) |

Łączny czas generacji dla 20 pytań to ok. 12 s. Czasy pochodzą z jednego uruchomienia, nie obejmują ładowania modeli ani budowy indeksu, a średnia retrievalu jest zawyżona przez pojedyncze wolniejsze wywołania.


## Zastosowanie

Prototyp dydaktyczny: pytania i odpowiedzi nad małym, lokalnym korpusem po polsku, z możliwością sprawdzenia źródła przez człowieka. Nadaje się do demonstracji na tym korpusie. Nie nadaje się do decyzji, w których błędna odpowiedź ma istotne skutki, ani do wdrożenia na innych zbiorach dokumentów bez ponownej ewaluacji.

## Ograniczenia

- Korpus ma 8 dokumentów, więc `doc_hit@3` jest łatwym testem; wyniki nie przenoszą się na większe zbiory.
- DEV ma tylko 12 pytań, a konfiguracje różnią się decyzją na jednym z nich.
- `term_correct` sprawdza obecność ciągów znaków, a nie poprawność całej odpowiedzi.
- Walidacja cytowań nie sprawdza, czy fragment wspiera odpowiedź ani czy wszystkie cytaty są potrzebne.
- Abstencja zależy wyłącznie od modelu i może zawieść przy fragmentach podobnych tematycznie.
- Na TEST jest 20 pytań (5 unanswerable), więc przedziały ufności są szerokie (0,15–0,47), a przedziały `[1, 1]` nie oznaczają pewności.
- Judge nie wykrył żadnego błędu (kappa = 0), więc nie wiemy, czy potrafi je wykrywać; widzi tylko przekazany kontekst, więc nie wykryje błędów retrievalu.
- TEST został użyty jednorazowo, więc nie służy do dalszego strojenia; `chunk_40` nie był na nim uruchamiany, więc wpływu wyboru chunkingu na TEST nie znamy.
- Chunki po 20 słów tną informację na granicach (Q07 na DEV, Q20 i Q26 na TEST); problem wykrywa dopiero ręczny audyt.

## Decyzja o gotowości systemu

**Gotowy do demonstracji na tym korpusie. Niegotowy do ograniczonego wdrożenia.**

Za demonstracją: brak zmyślonych odpowiedzi (0/5 na pytaniach unanswerable), `json_valid` i `schema_valid` 20/20, cytowania istnieją i wskazują właściwe dokumenty (14/14), `human_correct` 19/20, a każdą odpowiedź można zweryfikować przez źródło. Przeciw wdrożeniu: korpus syntetyczny z 8 dokumentami (łatwy retrieval), 20 pytań TEST i szerokie przedziały ufności, błąd cięcia na granicy chunku powtarzający się na DEV i TEST, brak zweryfikowanego sposobu automatycznego wykrywania błędów (`term_correct` zaniża, judge nie wykrył żadnego błędu).

**Najwyższy priorytet kolejnego eksperymentu:** porównać chunking respektujący granice zdań (z overlapem) z obecnym `chunk_20` na nowym, większym zbiorze pytań (co najmniej 60, w tym co najmniej 20 unanswerable; zbiór nowy, bo TEST został już użyty), oceniając wynik ręczną skalą z zadania 2. Miarą sukcesu jest spadek liczby odpowiedzi niekompletnych lub niepopartych z powodu cięcia chunku (na TEST 2/14: Q20, Q26) bez wzrostu kosztu promptu.

## Finalna konfiguracja

| ustawienie | wartość |
|---|---|
| chunking | 20 słów, overlap 5 |
| retriever | dense, `multilingual-e5-small` |
| `top_k` | 3 |
| generator | `gemma3:4b` |
| `temperature` / `num_ctx` | 0 / 4096 |

**Uzasadnienie:** `chunk_20` ma tę samą skuteczność na pytaniach answerable co `chunk_40`, jedną poprawną abstencję więcej i tańszy prompt. Jest to wybór wstępny, oparty na małej próbie.
