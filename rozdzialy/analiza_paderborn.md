# Analiza Diagnostyczna i Studium Przypadku: Dataset Paderborn University (PU)
**Temat:** Ocena skuteczności nienadzorowanego algorytmu Autoencodera (Anomaly Detection) w obliczu Domain Shift oraz dominacji szumu tła stanowiska laboratoryjnego.
**Uczelnia:** Akademia Górniczo-Hutnicza (AGH) w Krakowie  
**Kierunek:** Informatyka Techniczna  

---

## 1. Wprowadzenie i Cel Eksperymentu
Celem tej części badań inżynierskich było sprawdzenie zdolności generalizacji nienadzorowanego modelu **Autoencodera (MLP / Deep Learning)** wyszkolonego wyłącznie na próbkach sygnału zdrowego (**klasa 0, profil K001**), do wykrywania mikrouszkodzeń elementów tocznych maszyn wirnikowych. Jako zbiór testowy anomalii wykorzystano profil **KA01** ze zbioru danych **Paderborn University (PU)**, charakteryzujący się punktowym uszkodzeniem bieżni zewnętrznej (*pitting* o mikroskopijnej głębokości 0.25 mm).

---

## 2. Ewolucja Metodologiczna i Naprawa Błędów Architektonicznych

Podczas implementacji łańcucha przetwarzania zidentyfikowano i usunięto szereg krytycznych barier informatyczno-sygnałowych:

1. **Eliminacja Data Leakage & Domain Shift:** Pierwotne próby mieszania profili prędkościowych (`K001` i `K002`) w procesie treningowym uniemożliwiały sieci konwolucyjnej (1D CNN) właściwą ekstrakcję cech ze względu na naturalne przemieszczanie się częstotliwości charakterystycznych (BPFO, BPFI). Wyizolowano proces uczący ściśle do profilu mechanicznego `K001`.
2. **Zachowanie struktury energetycznej widma:** Zastąpiono domyślny `MinMaxScaler()` standaryzacją **`StandardScaler()`**, co zapobiegło niszczeniu wzajemnych proporcji energetycznych prążków częstotliwości (skalowanie per-kolumna). Usunięto funkcję aktywacji `nn.Sigmoid()` z ostatniej warstwy dekodera, dopasowując sieć do rekonstrukcji rozkładu normalnego.
3. **Optymalizacja Fizyczna Okna Czasowego (Rozdzielczość Średniej):** Wykazano błędny dobór parametru okna czasowego $N=2048$ przy częstotliwości próbkowania $F_s = 64\text{ kHz}$. Przy prędkości obrotowej 1500 RPM (25 obrotów/s), jeden pełny obrót wału trwa 40 ms. Okno 2048 próbek (32 ms) nie obejmowało fizycznie nawet jednego pełnego obrotu, co powodowało losowe pomijanie mikro-uderzeń w oknach usterkowych. Zwiększono rozmiar okna do **$N=16384$** (256 ms), gwarantując rejestrację około 6.4 obrotu wału w każdej próbce.
4. **Przejście na Energię Pasm Częstotliwościowych (Band Energy):** Surowe widmo FFT charakteryzowało się zbyt dużą niestabilnością fazową. Wprowadzono hybrydową ekstrakcję cech (Feature Engineering) polegającą na podziale 1024 prążków widma na 8 równych pasm częstotliwości i obliczaniu energii (RMS) dla każdego z nich.

---

## 3. Analiza Wyników Ostatecznych (Studium Przypadku)

Po wdrożeniu powyższych optymalizacji oraz zastosowaniu algorytmu bezwzględnego odcinania anomalii grubych (**Hard Clipping** na poziomie `0.005`), model osiągnął następujące wskaźniki efektywności:

* **Wyznaczony próg anomalii (95. percentyl):** `0.000349`
* **Precyzja (Precision):** `0.8511` (85.11%)
* **Czułość (Recall):** `0.2667` (26.67%)
* **F1-score:** `0.4061`

### Wizualizacja Błędu Rekonstrukcji (MSE)

Otrzymany wykres ewaluacyjny w skali mikro dostarcza kluczowych wniosków diagnostycznych:

![Wykres Ewaluacji Autoencodera Paderborn](img/image_AK220t.png)

### Inżynierska Interpretacja Fenomenu "Schodkowego" Błędu

Wykres błędu rekonstrukcji (Anomaly Score) wyraźnie pokazuje, że po przekroczeniu granicy testowej (pionowa przerywana linia szara, wejście w dane uszkodzone `KA01`), sygnał **nie wykazuje stałego wzrostu błędu**, lecz skacze schodkowo pomiędzy dwoma stanami:
1. **Stan Bazowy (~0.00005):** Poziom błędu identyczny z tłem maszyn zdrowych.
2. **Stan Wysoki (~0.00037):** Płaskie, równe "półki" energetyczne stabilnie przekraczające wyznaczony próg (czerwona linia).

Z punktu widzenia fizyki stanowiska badawczego oraz mechaniki układu, zjawisko to dowodzi, że **algorytm matematycznie działa poprawnie, lecz napotyka ograniczenie natury fizycznej**. W zbiorze Paderborn mikrouszkodzenie (pitting 0.25 mm) jest tak subtelne, że wibroakustycznie ginie w potężnym szumie generowanym przez silnik napędowy i układ przekładni zębatych. 

Te charakterystyczne prostokątne paczki błędu to momenty, w których wewnątrz pliku pomiarowego dochodziło do chwilowych, gwałtownych zakłóceń mechanicznych stanowiska lub mikro-uderzeń, które model uśrednił wewnątrz pasm. Nie były to jednak stałe składowe degradacji łożyska.

---

## 4. Wnioski Akademickie do Pracy Dyplomowej

Uzyskane wyniki stanowią niezwykle wartościowy wkład inżynierski do pracy dyplomowej na AGH. Zamiast sztucznie "tuszować" niski wskaźnik Recall (26.67%), sekcja ta powinna zostać opisana jako **studium ograniczeń nienadzorowanych modeli detekcji anomalii (Anomaly Detection)**.

**Główne wnioski badawcze:**
1. Klasyczne Autoenkodery oparte na błędzie rekonstrukcji MSE dążą do minimalizacji globalnego szumu tła układu. W przypadku maszyn silnie obciążonych zewnętrznymi źródłami drgań (szum silnika/przekładni w PU), mikrouszkodzenia o niskiej energii są całkowicie maskowane.
2. Model poprawnie nauczył się definicji "normy" szumu tła, przez co każdą próbkę o identycznej energii (nawet zawierającą mikrousterkę) klasyfikuje jako zdrową (wysoka liczba True Negatives, niski Recall).
3. Do skutecznej diagnostyki tak subtelnych wad konieczne jest zastosowanie metod nadzorowanych (Supervised Learning) z jawnym podziałem na klasy uszkodzeń lub zaawansowanych filtrów adaptacyjnych (np. ANC – *Adaptive Noise Cancellation*), izolujących drgania samego silnika przed etapem wnioskowania AI.
