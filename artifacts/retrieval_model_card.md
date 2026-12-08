# Karta retrievera: `intfloat/multilingual-e5-small` (dense retrieval, polski korpus kontrolny)

Wersja artefaktu: 1.0 (grudzień 2026). Źródło: notebook `lab_8/008_Retrieval_Battle.ipynb` (Laboratorium 8). Konfiguracja do wczytania: `artifacts/retriever_config.json`. Opis modelu językowego z laboratorium 6: `artifacts/local_llm_model_card.md`.

Wybrany retriever: **`dense`** (sam E5, bez BM25, RRF i rerankera), `rank_depth = 20`, **`top_k = 5`** dokumentów przekazywanych do generatora w laboratorium 9. Zestawienie z pozostałymi wariantami (BM25, RRF, RRF + cross-encoder) jest poniżej.

## Korpus i qrels

- **Korpus:** 34 krótkie dokumenty po polsku (fakty o uczelniach i Tatrach, pojęcia NLP i retrievalu, identyfikatory syntetyczne). Indeksowane jest pole `text`, bez `title`.
- **Zapytania:** 37 zapytań w 6 wstępnych typach (`semantic` 12, `lexical` 6, `paraphrase` 6, `mixed` 5, `hard` 4, `morph` 4). Typy nie są rozłączną klasyfikacją zjawisk.
- **Qrels:** robocze oceny 0/1/2 (37 ocen `2`, 4 oceny `1`). Brak oceny liczy się jako 0, więc nie wszystkie pary zostały ocenione ręcznie. Dokumenty D31-D34 nie mają żadnej oceny (są dystraktorami).
- **Dane syntetyczne i małe grupy** nie pozwalają uogólniać wyników na cały język polski.

## Konfiguracja

| | |
|---|---|
| `retriever` | `dense` |
| model | `intfloat/multilingual-e5-small`, prefiksy `"query: "` i `"passage: "`, `normalize_embeddings=True` |
| podobieństwo | cosinus (iloczyn skalarny znormalizowanych wektorów), bez progu score |
| `rank_depth` | 20 |
| `top_k` | 5 |
| remisy | rosnąco po `doc_id` |
| BM25, RRF, reranker | nieużywane (`null`) |

## Wyniki (37 zapytań, macro average)

| wariant | Recall@1 | Recall@5 | Recall@10 | MRR@20 | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| BM25 `regex` | 0.608 | 0.649 | 0.649 | 0.666 | 0.648 |
| BM25 `prefix6` | 0.784 | 0.824 | 0.824 | 0.841 | 0.816 |
| **E5 (wybrany)** | 0.770 | **0.946** | 0.973 | 0.872 | 0.879 |
| RRF `rrf_k = 20` | 0.770 | 0.932 | 0.973 | 0.861 | 0.860 |
| RRF `rrf_k = 60` | 0.770 | 0.905 | 0.973 | 0.860 | 0.849 |
| RRF + CE@3 | 0.784 | 0.932 | 0.973 | 0.875 | 0.869 |
| RRF + CE@10 | 0.865 | 0.946 | 0.973 | 0.935 | 0.936 |

E5 dorównuje najlepszemu wariantowi pod względem Recall@5 (0.946) i Recall@10 (0.973), a wyraźnie przegrywa tylko w kolejności najwyższych pozycji (Recall@1 0.770 wobec 0.865, nDCG@5 0.879 wobec 0.936 dla RRF + CE@10). Wyniki w podziale na typy: E5 ma 1.000 dla `lexical`, `semantic`, `morph`, a najsłabiej radzi sobie z `paraphrase` (nDCG@5 0.488, Recall@10 0.833).

## Koszt (CPU, `float32`)

| | średnie opóźnienie [ms] | p95 [ms] | uwagi |
|---|---:|---:|---|
| BM25 `prefix6` | 0.041 | 0.065 | |
| **E5 (wybrany)** | **8.07** | **8.72** | kodowanie zapytania dominuje czas |
| RRF `rrf_k = 20` | 8.20 | 8.97 | |
| RRF + CE@3 | 27.27 | 29.37 | sam cross-encoder: 13.2 ms (p95 14.3) |
| RRF + CE@10 | 34.86 | 38.84 | sam cross-encoder: 21.0 ms (p95 23.3) |

Przygotowanie reprezentacji: zakodowanie korpusu przez E5 ok. 56 ms (jednorazowo). Ładowanie modelu z dysku ok. 2.0 s. Embeddingi korpusu: 52 kB (34 x 384 x 4 B), wagi modelu: ok. 470 MB. Czas opóźnienia mierzono po rozgrzewce, każde zapytanie 3 razy, bez cache'owania wyników.

## Środowisko

macOS 26.7.3 (arm64), CPU (bez GPU), `float32`. Python 3.14.2, `sentence-transformers` 6.2.0, `transformers` 5.21.0, `torch` 2.14.1, `rank-bm25` 0.2.2, `numpy` 2.5.4, `pandas` 3.1.0. Pomiary pochodzą z jednego uruchomienia i zmieniają się o kilkanaście procent między uruchomieniami.

## Najważniejszy błąd i ograniczenie

- **Negacja (Q24):** dla zapytania „system klasyfikacyjny, który nie używa BERT-a” E5 stawia D27 („System wykorzystuje model BERT”) przed D26 („System nie wykorzystuje modelu BERT”), czyli embedding nie rozróżnia kierunku zdania. Oba dokumenty są jednak w top-5, więc generator widzi je oba. Eksperyment kontrolny z dokumentem kontrastowym („System nie działałby bez modelu BERT…”) pokazał, że w E5 trafia on na 1. miejsce dla Q24.
- **Parafrazy bez wspólnych słów:** najsłabsza grupa (`paraphrase`: nDCG@5 0.488). W Q32 („zmyślone fakty podawane przez czatbota”) dokument o halucynacji nie trafia do top-20 żadnej metody.
- **Wnioskowanie czasowe (Q27):** zapytanie o szkołę działającą od początku dwudziestolecia międzywojennego zwraca na 1. miejscu Politechnikę Krakowską (1945) przed AGH (1919).
- **Łagodny pomiar Recall@5:** korpus ma 34 dokumenty, więc top-5 to ok. 15% korpusu. Przy większym korpusie Recall@5 będzie niższy.
- **Wybór konfiguracji** (tokenizacja, `rrf_k`, `candidate_k`) odbył się na tych samych 37 zapytaniach, na których oceniamy, więc nie jest to niezależna walidacja.

## Uzasadnienie decyzji

Wybrano sam E5, a nie wariant o najwyższym nDCG@5 (RRF + CE@10: 0.936). Do generatora trafia `top_k = 5` dokumentów, więc istotne jest, czy relewantny dokument znajdzie się w top-5, a nie na którym miejscu: Recall@5 wynosi 0.946 zarówno dla E5, jak i dla RRF + CE@10, a Recall@10 0.973 dla wszystkich wariantów łączących metody. RRF + CE@10 daje lepszą kolejność (Recall@1 +0.095), ale kosztuje ok. 4.3x większe opóźnienie (35 ms wobec 8 ms), dodatkowy model (ok. 470 MB, 1.7 s ładowania) i dodatkową złożoność. RRF nie poprawił E5 (nDCG@5 0.860 wobec 0.879) i w kilku przypadkach pogorszył wynik: w Q28 („jedna z najdawniejszych szkół wyższych…”) E5 ma właściwy dokument (D02) na 1. miejscu, a RRF spycha go na 4., bo BM25 nie zwraca go w ogóle i wynosi nierelewantne dokumenty. Jeśli w laboratorium 9 do generatora będą trafiać 1-3 dokumenty albo wystąpi długi kontekst, warto wrócić do wariantu `rrf_rerank` z `candidate_k = 10`.
