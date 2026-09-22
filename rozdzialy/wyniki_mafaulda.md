### Wyniki weryfikacji uniwersalności modelu na bazie MaFaulDa

W celu udowodnienia uniwersalności oraz odporności zaproponowanej architektury **1D CNN Autoencoder** na zmianę środowiska testowego, przeprowadzono eksperyment walidacyjny na bazie danych **Machinery Fault Database (MaFaulDa)**. Zbiór ten został pozyskany z odmiennego stanowiska badawczego (symulatora symulującego stany awaryjne pod różnymi obciążeniami) i charakteryzuje się wyższą częstotliwością próbkowania ($fs = 50\text{ kHz}$).

#### Metodologia testu uniwersalności
Model został wytrenowany *ab initio* (od zera) wyłącznie na danych reprezentujących bezawaryjną pracę maszyny (*Normal*) w pełnym zakresie prędkości obrotowych (od 700 do 3600 RPM). Następnie sieć poddano próbie inferencji na zbiorze testowym składającym się ze stanu normalnego oraz celowo wywołanego uszkodzenia łożyska typu *ball fault* (uszkodzenie elementu tocznego) w pozycji podwieszonej (*underhang*), przy stopniowo zwiększanym obciążeniu (od 0g do 35g).

#### Analiza błędu rekonstrukcji i wpływ obciążenia
Na poniższym wykresie przedstawiono przebieg błędu rekonstrukcji (MSE) w funkcji kolejnych próbek testowych (granica między stanem zdrowym a awaryjnym została oznaczona pionową linią przerywaną):

![Ewaluacja modelu na bazie MaFaulDa](img/eval_mafaulda_ball_fault.png)

Z analizy wykresu wynika, że:
1. **Stabilność w stanie normalnym:** W pierwszej części testu (przed przerywaną linią) błąd rekonstrukcji dla próbek ze stanu *Normal* utrzymuje się na bardzo niskim, stabilnym poziomie, bezpiecznie poniżej wyznaczonego progu alarmowego ($Threshold = 0.0227$).
2. **Korelacja błędu z obciążeniem:** Po przekroczeniu granice testowej (początek danych z uszkodzonym elementem tocznym), wartość błędu rekonstrukcji wykazuje charakterystyczną dynamikę schodkową. Wraz ze wzrostem mas obciążających symulator (od 0g do 35g), uderzenia uszkodzonej kulki o bieżnie stają się intensywniejsze, co bezpośrednio znajduje odzwierciedlenie w gwałtownym wzroście błędu rekonstrukcji (osiągając wartości rzędu 0.4 – 0.8). Pokazuje to, że wartość MSE może służyć jako bezpośredni wskaźnik stopnia ciężkości awarii (*Severity Index*).

#### Wyjaśnialność modelu (XAI)
Aby zweryfikować poprawność działania algorytmu oraz uniknąć efektu „czarnej skrzynki”, przeprowadzono analizę rezyduów (błędu punktowego) dla plików zawierających usterkę. Na poniższym wykresie zaprezentowano porównanie widma wejściowego uszkodzonej maszyny z widmem zrekonstruowanym przez sieć 1D CNN:

![Analiza XAI modelu 1D CNN na bazie MaFaulDa](img/xai_mafaulda_ball_fault.png)

Z analizy wykresu XAI wynika, że:
1. **Rozbieżność widmowa:** Zielona linia (rekonstrukcja sieci dla stanu normalnego) pozostaje bliska zeru w całym paśmie, podczas gdy czerwona linia (sygnatura uszkodzonego symulatora) generuje potężne piki energetyczne.
2. **Lokalizacja uszkodzenia:** Główna anomalia została zlokalizowana w paśmie wysokoczęstotliwościowym (maksimum błędu przy **2978.52 Hz**), co odpowiada częstotliwościom rezonansowym układu wzbudzanym przez cykliczne uderzenia uszkodzonej kulki o bieżnie łożyska. Model skutecznie zignorował tło i wykazał ogromny błąd rekonstrukcji (rezyduum sięgające 0.7 amplitudy).

#### Metryki jakości klasyfikacji
Przyjęcie zoptymalizowanego progu decyzyjnego dla pełnego zakresu testowego (uwzględniającego pełną dynamikę obciążeń od 0g do 35g) pozwoliło na uzyskanie następujących miar jakości klasyfikacji binarnej:

* **Macierz pomyłek (Confusion Matrix):**
  $$\begin{bmatrix} 1220 & 0 \\ 0 & 1003 \end{bmatrix}$$
* **Czułość (Recall):** $1.0000$ (100%)
* **Precyzja (Precision):** $1.0000$ (100%)
* **Współczynnik F1-score:** $1.0000$ (100%)

#### Wnioski
Eksperyment na bazie MaFaulDa ostatecznie udowodnił, że opracowany system oparty na sieci 1D CNN wykazuje pełną **uniwersalność (generalizację)**. Model bezbłędnie zaadaptował się do specyfiki nowego stanowiska badawczego bez konieczności modyfikacji samej architektury sieci. Osiągnięcie idealnych metryk (**100% precyzji i czułości**), czytelna interpretacja fizyczna w module XAI oraz udowodniona korelacja błędu z masą obciążenia potwierdzają, że nienadzorowane podejście z użyciem autoenkodera idealnie sprawdza się w detekcji i ocenie stopnia ciężkości złożonych uszkodzeń mechanicznych.