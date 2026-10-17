# Zbiór danych Paderborn University (PU) — łożyska toczne i predictive maintenance

## 1. Cel i zakres dokumentu

Ten dokument opisuje zbiór **Bearing Data Center** Uniwersytetu w Paderborn (PU) oraz jego lokalną kopię w tym repozytorium. Zawiera charakterystykę stanowiska, strukturę plików i nazw, warunki pracy, dostępne typy uszkodzeń, wskazówki do przygotowania danych i zalecenia dotyczące eksperymentów z diagnostyką predykcyjną maszyn wirnikowych.

## 2. Czym jest ten zbiór

Zbiór powstał na potrzeby monitorowania stanu łożysk i porównywania metod diagnostycznych. Pomiary wykonano na stanowisku elektromechanicznego układu napędowego wyposażonym w łożyska kulkowe typu **6203**. Zarejestrowano zsynchronizowane sygnały drgań i prądu silnika, a także wielkości opisujące pracę stanowiska, m.in. prędkość obrotową, moment obciążenia, siłę promieniową i temperaturę.

Oficjalny zbiór obejmuje **32 stany łożyska**:

| Grupa | Liczba stanów | Znaczenie kodu |
|---|---:|---|
| Łożyska nieuszkodzone | 6 | `K` |
| Uszkodzenia sztucznie wprowadzone | 12 | `KA` |
| Uszkodzenia rzeczywiste, uzyskane w testach przyspieszonego zużycia | 14 | `KI` i `KB` |

W każdym stanie wykonano 20 pomiarów w każdym z czterech ustawień pracy. Pojedynczy pomiar trwa 4 sekundy i jest zapisany jako plik MATLAB `.mat`. Daje to **80 plików pomiarowych na stan**.

> Zbiór zawiera różne stany łożysk mierzone w określonych warunkach, a nie kompletną historię degradacji jednego łożyska od stanu nowego do awarii. Jest więc dobrym materiałem do **diagnostyki stanu, klasyfikacji uszkodzeń i detekcji anomalii**, ale sam w sobie nie dostarcza bezpośrednich etykiet czasu do awarii (RUL).

## 3. Lokalna kopia w repozytorium

Kopia znajduje się w katalogu `datasets/Paderborn/`. W chwili przygotowania tego opisu zawiera:

- 32 katalogi stanów łożyska,
- 2 560 plików `.mat` — po 80 na katalog,
- 64 pliki `.pdf` — kartę opisu stanu i dziennik pomiarów dla każdego katalogu,
- około 22,37 GB danych (około 20,83 GiB).

Układ katalogu:

```text
datasets/Paderborn/
├── K001/
│   ├── K001.pdf
│   ├── measuring_log_K001.pdf
│   ├── N09_M07_F10_K001_1.mat
│   └── ...
├── KA01/
│   ├── KA01.pdf
│   ├── measuring_log_KA01.pdf
│   └── ...
└── ...
```

Każdy katalog odpowiada jednemu stanowi łożyska. Pliki PDF dołączone do niego są istotnym źródłem metadanych: karta opisuje dane i rodzaj uszkodzenia, a dziennik pomiarów zawiera informacje o rejestracji. Przy tworzeniu etykiet należy weryfikować szczegóły uszkodzenia w tych dokumentach, zamiast wywnioskować je wyłącznie z numeru katalogu.

## 4. Ustawienia pracy stanowiska

W każdym ustawieniu trzy podstawowe parametry pracy były utrzymywane na stałym poziomie podczas pomiaru:

| Kod ustawienia w nazwie | Prędkość `N` | Moment `M` | Siła promieniowa `F` |
|---|---:|---:|---:|
| `N15_M07_F10` | 1 500 obr./min | 0,7 Nm | 1 000 N |
| `N09_M07_F10` | 900 obr./min | 0,7 Nm | 1 000 N |
| `N15_M01_F10` | 1 500 obr./min | 0,1 Nm | 1 000 N |
| `N15_M07_F04` | 1 500 obr./min | 0,7 Nm | 400 N |

Temperatura stanowiska była utrzymywana w przybliżeniu w zakresie 45–50 °C. Zmiany ustawień tworzą użyteczny test odporności modelu na **zmianę warunków pracy (operating-condition/domain shift)**. W szczególności zmiana prędkości wpływa na częstotliwości składowych związanych z obrotem i uszkodzeniami łożyska.

## 5. Nazewnictwo i interpretacja plików

Przykładowa nazwa:

```text
N09_M07_F10_KA01_1.mat
```

Jej części oznaczają:

| Fragment | Znaczenie |
|---|---|
| `N09` | prędkość 900 obr./min |
| `M07` | moment obciążenia 0,7 Nm |
| `F10` | siła promieniowa 1 000 N |
| `KA01` | identyfikator stanu/łożyska |
| `_1` | numer pomiaru w danym ustawieniu (od 1 do 20) |
| `.mat` | plik MATLAB |

W każdym katalogu występuje 20 plików na każde z czterech ustawień. Identyfikator stanu jest osobnym wymiarem od ustawienia pracy: na przykład `K001` oznacza stan łożyska, a `N09_M07_F10` opisuje warunki, w których zarejestrowano pomiar.

Pliki `.mat` zawierają zagnieżdżoną strukturę MATLAB. Sama nazwa pliku nie opisuje kanałów ani ich jednostek. Przed ekstrakcją cech należy sprawdzić strukturę każdego pliku i wybrać właściwy kanał pomiarowy, zamiast polegać na założeniu o kolejności lub nazwie zmiennej.

## 6. Wskazówki do zadań predictive maintenance

### 6.1 Zadania, do których zbiór jest odpowiedni

- **Klasyfikacja stanu:** stan zdrowy kontra uszkodzony.
- **Klasyfikacja typu uszkodzenia:** np. uszkodzenie bieżni wewnętrznej lub zewnętrznej, po zweryfikowaniu etykiet w kartach stanu.
- **Detekcja anomalii:** uczenie na zdrowych łożyskach i ocena, czy pomiar odbiega od rozkładu normalnego.
- **Ocena odporności na warunki pracy:** trening i test przy różnych prędkościach, momentach lub siłach promieniowych.
- **Porównanie sygnałów:** analiza drgań i prądu silnika, także ich połączenia, jeżeli kanały i synchronizacja zostały poprawnie zidentyfikowane.

### 6.2 Ograniczenia dla prognozowania RUL

Predykcyjne utrzymanie ruchu często oznacza prognozę pozostałego czasu życia (**Remaining Useful Life, RUL**). Do nadzorowanego uczenia RUL potrzebna jest zwykle chronologiczna seria pomiarów z etykietami postępu degradacji lub czasem do awarii. Zbiór Paderborn opisany tutaj zawiera przede wszystkim osobne pomiary różnych stanów łożysk i nie należy traktować kolejnych numerów plików jako kolejnych etapów degradacji. Bez dodatkowej informacji o przebiegu testu nie należy tworzyć sztucznej etykiety RUL na podstawie numeru pliku.

## 7. Zalecany proces przygotowania i walidacji

1. **Rozpoznaj metadane i kanały.** Odczytaj strukturę `.mat`, sprawdź jednostki, częstotliwości próbkowania, długości sygnałów i kanały. Potwierdź informacje z dokumentacją stanu i dziennikiem pomiarów.
2. **Utrzymuj mapowanie próbek do źródła.** Dla każdego okna zachowaj identyfikator stanu, ustawienie pracy, numer pomiaru, kanał i indeks okna.
3. **Przygotuj sygnał.** Rozważ usunięcie składowej stałej, filtrację pasmową odpowiednią do celu, normalizację i ekstrakcję cech czasowych/częstotliwościowych lub reprezentację czasowo-częstotliwościową. Parametry dobieraj z uwzględnieniem fizycznych częstotliwości uszkodzeń i prędkości obrotowej.
4. **Dziel dane przed ekstrakcją okien.** Okna z tego samego pliku pomiarowego są silnie zależne. Nie umieszczaj sąsiadujących okien ani fragmentów tego samego pomiaru jednocześnie w treningu i teście.
5. **Weryfikuj generalizację osobno.** Raportuj wyniki dla podziału wewnątrz tego samego łożyska/stanu oraz testu na niewidzianym łożysku/stanie. Osobno testuj zmianę ustawienia pracy.
6. **Dopasowuj przetwarzanie tylko na treningu.** Skaler, redukcja wymiaru, selekcja cech i próg anomalii muszą być dopasowane na części treningowej, a potem bez ponownego dopasowania stosowane do walidacji i testu.
7. **Raportuj więcej niż accuracy.** Dla niezbalansowanych klas używaj m.in. precision, recall, F1, PR-AUC, macierzy pomyłek oraz wyników per ustawienie i per stan. W detekcji anomalii jawnie opisz sposób wyboru progu.

## 8. Zastosowanie w bieżącym projekcie

W projekcie Paderborn jest wykorzystywany przez skrypty z katalogu `src/model_paderborn/`. Aktualna konfiguracja i przetwarzanie implementują następujący eksperyment:

- `FS = 64000` próbek/s oraz okna `N = 16384` próbek, bez nakładania;
- dla każdego okna usuwana jest średnia, obliczane jest widmo FFT, a widmo amplitudowe dzielone na 8 pasm;
- cechą pasma jest RMS amplitud jego składowych;
- wejściem autoenkodera jest 8-wymiarowy wektor cech; skaler `StandardScaler` jest dopasowywany na danych treningowych;
- autoenkoder ma strukturę `8 → 16 → 4 → 16 → 8` i jest uczony z błędem rekonstrukcji MSE;
- kod treningowy ładuje z katalogu `K001` maksymalnie 40 plików, a kod ewaluacji porównuje wybrane dane `K001` z danymi `KA01`.

**Ważne zastrzeżenia do interpretacji bieżących wyników:**

- Wartość 64 kHz pochodzi z konfiguracji projektu. Zweryfikuj ją dla konkretnych kanałów i plików na podstawie metadanych/dokumentacji przed przeliczeniem osi częstotliwości.
- Wstępne przetwarzanie wyszukuje największą numeryczną tablicę w strukturze `.mat`. Nie gwarantuje to, że wybrana tablica jest właściwym kanałem drgań lub prądu; należy jawnie zidentyfikować i wybierać kanał pomiarowy.
- Pliki są sortowane leksykograficznie. Limit `max_files=40` pobiera w `K001` pierwsze 20 plików `N09_M07_F10` i 20 plików `N15_M01_F10`, a nie jedną konfigurację pracy. W `KA01` limit 10 oznacza 10 pierwszych nazw plików dla jednego ustawienia (`N09_M07_F10`), przy czym leksykograficzna kolejność numerów to m.in. `_1`, `_10`, `_11`, …, `_19`, `_2`.
- W rezultacie porównanie treningu/testu nie jest prostym porównaniem danych przy identycznym ustawieniu pracy. Wyniki mogą odzwierciedlać jednocześnie stan łożyska i zmianę warunków pracy. Należy używać jawnego, parsowanego podziału po ustawieniu i numerze pomiaru, a wnioski opierać o kontrolowany protokół walidacji.
- Podział 80/20 po kolejności okien z połączonych plików nie jest równoważny niezależnemu podziałowi po pomiarach lub łożyskach. W zależności od celu może prowadzić do zależności między treningiem a testem albo do niezamierzonej zmiany domeny.
- Równe podzielenie indeksów FFT na pasma nie jest tym samym co pasma zaprojektowane według częstotliwości charakterystycznych łożyska. Pasma i preprocessing powinny być uzasadnione fizycznie i opisane w raporcie.

To są uwagi metodologiczne, a nie stwierdzenie, że wyniki istniejącego eksperymentu są niepoprawne. Określają, jakie dodatkowe kontrole są potrzebne, by przypisać wykrycia konkretnie uszkodzeniu łożyska.

## 9. Ograniczenia i ryzyka

- **Warunki laboratoryjne:** wyniki z kontrolowanego stanowiska nie gwarantują takiej samej skuteczności na innej maszynie lub instalacji przemysłowej.
- **Zależność od warunków pracy:** różnice w prędkości, obciążeniu i sile promieniowej mogą zmienić rozkład sygnału niezależnie od uszkodzenia.
- **Niezależność próbek:** okna wycięte z jednego pomiaru nie są niezależnymi obserwacjami; losowy podział okien może zawyżać ocenę.
- **Zakres etykiet:** etykiety stanu nie zastępują pełnej, czasowej historii degradacji i mogą nie wystarczyć do modelowania RUL.
- **Wybór kanału:** sygnał prądu, drgań i sygnały pomocnicze mają różne znaczenie diagnostyczne; analiza niewłaściwego pola z `.mat` prowadzi do błędnych wniosków.
- **Powtarzalność:** zachowuj ziarna losowe, wersje bibliotek, parametry filtracji, sposób podziału i identyfikatory plików w każdym eksperymencie.

## 10. Licencja i cytowanie

Według oficjalnego portalu Paderborn University dane są udostępniane na licencji **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**. Użycie niekomercyjne wymaga podania źródła; użycie komercyjne wymaga kontaktu z autorami/instytucją. Przed redystrybucją danych lub ich wykorzystaniem w innym celu należy sprawdzić aktualne warunki na stronie źródłowej.

Zalecane cytowanie publikacji:

> Christian Lessmeier, J. K. Kimotho, D. Zimmer, W. Sextro, “Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification,” European Conference of the Prognostics and Health Management Society, Bilbao, Spain, 2016.

Należy również wskazać KAt-DataCenter, Chair of Design and Drive Technology, Paderborn University oraz adres oficjalnego centrum danych.

## 11. Źródła

- [Oficjalna strona zbioru: Data Sets and Download](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/data-sets-and-download)
- [Opis ustawień pracy stanowiska](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/operating-conditions)
- [KAt-DataCenter — informacje o zbiorze i licencji](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter)
- Dokumenty PDF dołączone do każdego katalogu stanu w `datasets/Paderborn/` (karta łożyska i dziennik pomiarów).
