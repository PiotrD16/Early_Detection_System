### Wyniki weryfikacji uniwersalności modelu na bazie MaFaulDa

W celu udowodnienia uniwersalności oraz odporności zaproponowanej architektury **1D CNN Autoencoder** na zmianę środowiska testowego, przeprowadzono eksperyment walidacyjny na bazie danych **Machinery Fault Database (MaFaulDa)**. Zbiór ten został pozyskany z odmiennego stanowiska badawczego (symulatora symulującego stany awaryjne pod różnymi obciążeniami) i charakteryzuje się wyższą częstotliwością próbkowania ($fs = 50\text{ kHz}$).

#### Metodologia testu uniwersalności
Model został wytrenowany *ab initio* (od zera) wyłącznie na danych reprezentujących bezawaryjną pracę maszyny (*Normal*) w pełnym zakresie prędkości obrotowych (od 700 do 3600 RPM). Następnie sieć poddano próbie inferencji na zbiorze testowym składającym się ze stanu normalnego oraz celowo wywołanego uszkodzenia łożyska typu *ball fault* (uszkodzenie elementu tocznego) w pozycji podwieszonej (*underhang*), przy stopniowo zwiększanym obciążeniu (od 0g do 35g).

#### Analiza błędu rekonstrukcji i wpływ obciążenia
Na poniższym wykresie przedstawiono przebieg błędu rekonstrukcji (MSE) w funkcji kolejnych próbek testowych (granica między stanem zdrowym a awaryjnym została oznaczona pionową linią przerywaną):

![Ewaluacja modelu na bazie MaFaulDa](img/eval_mafaulda_ball_fault.png)

Z analizy wykresu wynika, że:
1. **Stabilność w stanie normalnym:** W pierwszej części testu (przed przerywaną linią) błąd rekonstrukcji dla próbek ze stanu *Normal* utrzymuje się na bardzo niskim, stabilnym poziomie, bezpiecznie poniżej wyznaczonego progi alarmowego ($Threshold = 0.0227$).
2. **Korelacja błędu z obciążeniem:** Po przekroczeniu granicy testowej (początek danych z uszkodzonym elementem tocznym), wartość błędu rekonstrukcji wykazuje charakterystyczną dynamikę schodkową. Wraz ze wzrostem mas obciążających symulator (od 0g do 35g), uderzenia uszkodzonej kulki o bieżnie stają się intensywniejsze, co bezpośrednio znajduje odzwierciedlenie w gwałtownym wzroście błędu rekonstrukcji (osiągając wartości rzędu 0.4 – 0.8).

#### Metryki jakości klasyfikacji
Przyjęcie zoptymalizowanego progu decyzyjnego pozwoliło na uzyskanie następujących miar jakości klasyfikacji binarnej:

* **Macierz pomyłek (Confusion Matrix):**
  $$\begin{bmatrix} 1220 & 0 \\ 182 & 1038 \end{bmatrix}$$
* **Czułość (Recall):** $0.8508$ (ok. 85.1%)
* **Precyzja (Precision):** $1.0000$ (100%)
* **Współczynnik F1-score:** $0.9194$ (ok. 0.92)

#### Wnioski
Eksperyment na bazie MaFaulDa udowodnił, że opracowany system oparty na sieci 1D CNN wykazuje wysoką **uniwersalność (generalizację)**. Model z sukcesem zaadaptował się do specyfiki nowego stanowiska badawczego bez konieczności modyfikacji samej architektury sieci. Osiągnięcie **100% precyzji** (brak fałszywych alarmów w stanie normalnym) oraz współczynnika **F1-score na poziomie 0.92** potwierdza, że nienadzorowane podejście z użyciem autoenkodera skutecznie radzi sobie z detekcją złożonych uszkodzeń mechanicznych (takich jak defekty elementów tocznych), a wartość błędu rekonstrukcji może służyć jako bezpośredni wskaźnik stopnia ciężkości awarii (*Severity Index*).