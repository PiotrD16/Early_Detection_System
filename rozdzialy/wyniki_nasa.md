### Wyniki ewaluacji modelu 1D CNN oraz analiza wyjaśnialności (XAI)

W celu weryfikacji skuteczności zaproponowanego systemu detekcji anomalii, przeprowadzono pełny cykl testowy na referencyjnym zbiorze danych **NASA IMS Bearing Dataset** (Zestaw 1, Łożisko nr 3). Model został wytrenowany wyłącznie na danych reprezentujących początkową, stabilną fazę pracy maszyny (stan "zdrowy"), a następnie przetestowany na całym cyklu życia łożyska aż do momentu jego całkowitego zniszczenia.

#### Optymalizacja i wygładzanie decyzji
W celu ograniczenia liczby fałszywych alarmów wynikających z chwilowych zakłóceń sygnału, w systemie zastosowano dwustopniową filtrację decyzyjną:
1. **Wygładzanie sygnału (Średnia krocząca - SMA):** Wartości błędu rekonstrukcji (MSE) poddano filtracji okienkowej o szerokości 5 próbek, co pozwoliło wyeliminować szybkie, losowe skoki szumu tła.
2. **Filtracja czasowa (Histereza):** Alarm zostaje wzbudzony dopiero w momencie, gdy wygładzony błąd rekonstrukcji przekracza wyznaczony próg przez co najmniej **7 kolejnych okien czasowych** (plików pomiarowych).

#### Analiza błędu rekonstrukcji w czasie
Na poniższym wykresie przedstawiono przebieg wygładzonego błędu rekonstrukcji w funkcji czasu (kolejnych plików pomiarowych):

![Ewaluacja zoptymalizowanego modelu 1D CNN](img/eval_nasa_1d_cnn.png)
*(Uwaga: Zadbaj o to, aby plik z wykresem nazwanym `eval_nasa_1d_cnn.png` znajdował się w folderze `img` względem tego pliku `.md`, lub dostosuj ścieżkę do swojej struktury).*

Z analizy wykresu wynika, że:
1. **Faza stabilna:** Przez większość czasu trwania eksperymentu (pliki 0 – ok. 1500) błąd rekonstrukcji utrzymuje się na stałym, niskim poziomie poniżej wyznaczonego progu alarmowego (*Threshold*). Oznacza to, że sieć poprawnie rozpoznaje cechy widmowe jako tożsame z wyuczonym wzorcem normalności.
2. **Faza predykcji (Trend narastający):** W okolicach pliku 1500 widoczny jest systematyczny, łagodny wzrost błędu rekonstrukcji. Stanowi to kluczowy dowód na poprawność działania algorytmu predykcyjnego – system zaczął rejestrować mikrozmiany w sygnaturze widmowej łożyska na długo przed nastąpieniem oficjalnego momentu awarii.
3. **Faza krytyczna:** Tuż przed końcem testu (powyżej pliku 2000) błąd rekonstrukcji gwałtownie szybuje w górę o kilka rzędów wielkości, co jednoznacznie sygnalizuje katastrofalne uszkodzenie elementu mechanicznego.

#### Interpretacja modelu i Wyjaśnialność (XAI)
Aby uniknąć efektu „czarnej skrzynki”, w systemie zaimplementowano moduł wyjaśnialności oparty na analizie rezyduów (błędu punktowego w dziedzinie częstotliwości). Na poniższym wykresie zaprezentowano porównanie widma wejściowego zniszczonego łożyska z widmem zrekonstruowanym przez sieć 1D CNN:

![Analiza XAI modelu 1D CNN](img/xai_nasa_1d_cnn.png)

Z wykresu XAI wynika, że:
* **Rozbieżność sygnału:** Zielona linia (rekonstrukcja sieci dla stanu zdrowego) pozostaje bliska zeru, podczas gdy czerwona linia (faktyczny sygnał z sensora w fazie awarii) wykazuje znaczną energię w całym paśmie. Świadczy to o tym, że uszkodzone łożysko generuje nienaturalne składowe widmowe, których model nie potrafił odtworzyć.
* **Identyfikacja uszkodzenia:** Analiza lokalnych maksimów błędu (pomarańczowy obszar rezyduów) wskazuje na wyraźne piki w okolicach teoretycznych częstotliwości uszkodzenia bieżni wewnętrznej (**BPFI $\approx$ 296.9 Hz**) oraz zewnętrznej (**BPFO $\approx$ 236.4 Hz**). Pozwala to na powiązanie detekcji anomalii z fizycznym stanem technicznym konkretnych podzespołów łożyska.

#### Metryki jakości klasyfikacji
Do oceny jakości detekcji wykorzystano miary klasyfikacji binarnej, wyznaczając zoptymalizowany próg decyzyjny ($Threshold = 0.095133$) na podstawie statystyk zbioru walidacyjnego oraz mnożnika bezpiecznej strefy. Otrzymano następujące wyniki:

* **Macierz pomyłek (Confusion Matrix):**
  $$\begin{bmatrix} 2012 & 44 \\ 0 & 100 \end{bmatrix}$$
* **Czułość (Recall):** $1.0000$ (100%)
* **Precyzja (Precision):** $0.6944$ (ok. 69.4%)
* **Współczynnik F1-score:** $0.8197$ (ok. 0.82)
* **Wskaźnik wczesnego wykrywania (EDR):** System zasygnalizował stan awaryjny o **100 plików wcześniej** względem oficjalnego momentu zakończenia eksperymentu.

#### Wnioski
Otrzymane wyniki potwierdzają wysoką skuteczność zoptymalizowanej architektury **1D CNN Autoencoder** wspartej mechanizmami filtracji krawędziowej oraz analizą XAI. Model osiągnął **100% czułości** (wykrył wszystkie rzeczywiste awarie) przy jednoczesnym ograniczeniu fałszywych alarmów dzięki zastosowaniu średniej kroczącej i histerezy. Współczynnik **F1-score na poziomie ~0.82**, poparty możliwością interpretacji fizycznej przyczyn awarii, dowodzi, że system idealnie wpisuje się w wymagania nowoczesnych przemysłowych systemów predykcyjnego utrzymania ruchu (*Predictive Maintenance*).