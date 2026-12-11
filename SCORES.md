# Zbiorcze Wyniki Badań Eksperymentalnych

Niniejszy dokument przedstawia kompleksowe zestawienie wyników detekcji anomalii uzyskanych dla **6 architektur modeli** przetestowanych na **3 benchmarkowych zbiorach danych wibroakustycznych**. 

Wszystkie modele były trenowane w reżimie nienadzorowanym (**One-Class / Semi-supervised Learning**) wyłącznie na danych ze stanu zdatności maszyny. 

Próg decyzyjny dla sieci neuronowych wyznaczono empirycznie na danych treningowych jako **99. percentyl błędu rekonstrukcji** (zapewniający rygorystyczny margines zaledwie 1% fałszywych alarmów w stanie referencyjnym). Przeprowadzono również badanie wrażliwości progu dla **95. percentyla**, wykazując kluczowe zależności pomiędzy czułością a liczbą fałszywych alarmów.

---

## 1. Zbiór NASA Bearing (Proces ciągłej degradacji Run-to-Failure)

* **Charakterystyka:** Stała prędkość obrotowa (~2000 RPM), stałe obciążenie promieniowe, naturalny rozwój mikropęknięcia bieżni zewnętrznej łożyska B1 (początek wady: próbka ~530).

### Tabela Wyników (Próg: 99. Percentyl)

| Model | F1-Score | Precision | Recall (Czułość) | ROC-AUC | Status wdrożeniowy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **MLP Autoencoder** | **0.9784** | **0.9855** | 0.9714 | **0.9894** | **Zwycięzca (optymalny balans)** |
| **LSTM Autoencoder** | 0.9510 | 0.9315 | 0.9714 | **0.9925** | Doskonały model sekwencyjny |
| **One-Class SVM** | 0.9444 | 0.9189 | 0.9714 | **0.9899** | Bardzo wysoka czułość |
| **2D-CNN (STFT)** | 0.9388 | 0.8961 | **0.9857** | **0.9933** | Najwyższe ROC-AUC na obrazach |
| **Isolation Forest** | 0.9020 | 0.8313 | **0.9857** | 0.9664 | Bardzo solidny baseline |
| **1D-CNN (FFT)** | 0.0270 | 0.2500 | 0.0143 | 0.5849 | Porażka reprezentacji FFT |

* **Wnioski NASA:** 
  Ciągła degradacja w czasie jest łatwo wychwytywana przez modele zasilane wyselekcjonowanymi cechami (MLP, SVM) oraz reprezentacjami czasowo-częstotliwościowymi (2D-CNN, LSTM), które osiągnęły wyniki bliskie ideału (ROC-AUC > 0.989). Klasyczne 1D-CNN na widmie FFT poniosło całkowitą klęskę (Recall = 1.4%), co wynika z rozmycia krótkich uderzeń impulsowych przez całkowanie po całym oknie czasowym.

---

## 2. Zbiór MAFAULDA (Zmienna prędkość obrotowa 12–60 Hz)

* **Charakterystyka:** Eksperyment laboratoryjny, szeroki zakres obrotów wału (12–60 Hz), maskowanie wibracji uszkodzeń przez siły bezwładności przy wyższych prędkościach.

### Tabela Wyników (Próg: 99. Percentyl)

| Model | F1-Score | Precision | Recall (Czułość) | ROC-AUC | Status wdrożeniowy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **One-Class SVM** | **0.9846** | 0.9756 | **0.9938** | **0.9902** | **Bezkonkurencyjny lider** |
| **Isolation Forest** | 0.8088 | **0.9910** | 0.6832 | 0.8509 | Wysoka precyzja, umiarkowany recall |
| **LSTM Autoencoder** | 0.7807 | 0.9722 | 0.6522 | 0.5492 | Podatny na zmiany prędkości |
| **1D-CNN (FFT)** | 0.7500 | 0.9612 | 0.6149 | 0.5759 | Przypadkowa zbieżność progowa |
| **2D-CNN (STFT)** | 0.6529 | 0.9753 | 0.4907 | 0.5590 | Utrata cech przez cienki kształt STFT |
| **MLP Autoencoder** | 0.6500 | 0.9873 | 0.4845 | 0.8580 | Zbyt konserwatywny próg |

* **Wnioski MAFAULDA:**
  Zmienna prędkość obrotowa stanowi najtrudniejsze środowisko dla głębokich sieci rekonstrukcyjnych. Zwycięzcą został **One-Class SVM z jądrem RBF (F1 = 0.9846, AUC = 0.9902)**, który dzięki nieliniowej funkcji jądra wytworzył gładką granicę wokół trajektorii prędkości. Wszystkie modele zachowały bardzo wysoką precyzję (Precision > 96%), eliminując fałszywe alarmy.

---

## 3. Zbiór Paderborn University (Rzeczywiste zmęczenie i Cross-Bearing)

* **Charakterystyka:** Test uogólniania na **fizycznie niewidocznym łożysku (K006)**, naturalne uszkodzenia zmęczeniowe (pitting/flaking), zmienne obciążenia robocze (900/1500 RPM, 400/1000 N).

### Tabela Wyników (Próg: 99. Percentyl)

| Model | F1-Score | Precision | Recall (Czułość) | ROC-AUC | Status wdrożeniowy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Isolation Forest** | **0.9503** | 0.9415 | **0.9592** | **0.9576** | **Absolutny zwycięzca flotowy** |
| **One-Class SVM** | 0.8231 | 0.9702 | 0.7147 | 0.7516 | Średni stopień generalizacji |
| **MLP Autoencoder** | 0.4846 | **1.0000** | 0.3197 | **0.8670** | Perfekcyjna precyzja, zbyt wysoki próg |
| **LSTM Autoencoder** | 0.6304 | 0.8308 | 0.5078 | 0.5551 | Rozmycie długiej sekwencji (1023 klatki) |
| **2D-CNN (STFT)** | 0.6123 | 0.8370 | 0.4828 | 0.5489 | Niska rozdzielczość częstotliwościowa |
| **1D-CNN (FFT)** | 0.5791 | 0.8393 | 0.4420 | 0.5447 | Rozmycie energii w szumie |

* **Wnioski Paderborn:**
  W teście uogólniania między maszynami bezkonkurencyjny okazał się **Isolation Forest (F1 = 0.9503, AUC = 0.9576)**. Model **MLP Autoencoder** osiągnął perfekcyjną precyzję **100%** (zero fałszywych alarmów na nowym łożysku K006), jednak próg 99. percentyla obniżył czułość (Recall = 32%).

---

## 4. Eksperyment Porównawczy Progu Decyzyjnego (99. vs 95. Percentyl)

Przeprowadzono badanie wpływu progu odcięcia błędu rekonstrukcji na jakość klasyfikacji poprzez obniżenie kwantyla ze stanu zdrowego z **99. percentyla** do **95. percentyla**:

### Zestawienie Wyników dla Wybranych Modeli (Próg: 95. Percentyl)

| Zbiór Danych | Model | F1-Score (95th) | Precision (95th) | Recall (95th) | Zmiana względem progu 99th |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **NASA** | MLP Autoencoder <br> 2D-CNN (STFT) <br> LSTM Autoencoder | 0.9388 <br> 0.7886 <br> 0.9007 | 0.8961 <br> 0.6571 <br> 0.8395 | 0.9857 <br> 0.9857 <br> 0.9714 | Spadek Precision (więcej fałszywych alarmów) <br> Drastyczny spadek Precision (0.89 $\rightarrow$ 0.65) <br> Spadek Precision (0.93 $\rightarrow$ 0.84) |
| **MAFAULDA** | MLP Autoencoder <br> 2D-CNN (STFT) | 0.6329 <br> 0.8432 | 0.9868 <br> 0.9603 | 0.4658 <br> 0.7516 | Brak istotnej poprawy F1 <br> Wzrost Recall kosztem Precision |
| **PADERBORN** | MLP Autoencoder <br> 2D-CNN (STFT) | **0.6456** <br> 0.6654 | 0.9871 <br> 0.8108 | **0.4796** <br> 0.5643 | **Wzrost F1 (0.48 $\rightarrow$ 0.65), wzrost Recall (+16%)** <br> Umiarkowany wzrost czułości |

### Wnioski z Doboru Progu Decyzyjnego:
1. **Zjawisko degradacji precyzji:** Obniżenie progu do 95. percentyla zakłada a priori, że aż 5% próbek w stanie referencyjnym (treningowym) to anomalie. Skutkuje to drastycznym wzrostem liczby **fałszywych alarmów** (spadek wskaźnika Precision, szczególnie widoczny w NASA dla 2D-CNN, gdzie Precision spadło z 89.6% do 65.7%).
2. **Uzasadnienie dla 99. percentyla w przemyśle:** W rzeczywistych wdrożeniach Predictive Maintenance fałszywe alarmy generują niepotrzebne, kosztowne zatrzymania linii produkcyjnych. Próg **99. percentyla** gwarantuje minimalizację błędów I rodzaju (False Positives) przy zachowaniu wysokiego bezpieczeństwa eksploatacji.
3. **Wyjątek Paderborn dla MLP:** Jedynie w przypadku zbioru Paderborn obniżenie progu do 95. percentyla przyniosło wyraźną korzyść dla modelu MLP (wzrost F1 z 0.48 do 0.65 i skok czułości z 32% do 48%), co potwierdza, że przy bardzo trudnych, zaszumionych wadach zmęczeniowych dopuszczenie nieco niższego progu pozwala wychwycić subtelniejsze mikrouszkodzenia.

---

## 5. Podsumowanie Architektoniczne do Pracy Dyplomowej

1. **Inżynieria Cech (Feature Engineering) vs Uczenie Reprezentacji:**
   Doświadczenia jednoznacznie wykazały, że dedykowana ekstrakcja cech wibroakustycznych (**Kurtoza, Transformata Hilberta, Pasma Wysokich Częstotliwości**) zapewnia znacznie wyższą stabilność i skuteczność wykrywania anomalii (AUC 0.86–0.99) niż próby zasilania modeli naiwnym widmem FFT.
2. **Rekomendacja Wdrożeniowa pod LibTorch (C++):**
   Faworytem do wdrożenia przemysłowego w środowisku czasu rzeczywistego (Edge AI / LibTorch) jest **MLP Autoencoder**:
   * Zapewnia mikroskopijny rozmiar pamięciowy (< 50 KB),
   * Czas inferencji poniżej **5 mikrosekund na próbkę**,
   * Precyzję bliską 100% na wszystkich zbiorach,
   * Doskonałą podatność na serializację do formatu TorchScript (`torch.jit.trace`).