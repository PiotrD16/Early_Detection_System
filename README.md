## Wyniki Badań: Porównanie Modeli Klasycznego ML (Isolation Forest vs One-Class SVM)

W pierwszym etapie badań porównano dwa fundamentalnie różne podejścia do nienadzorowanej detekcji anomalii (ang. *One-Class / Semi-supervised Learning*):
1. **Podejście podziału przestrzeni cech (Drzewiaste):** *Isolation Forest* (iForest).
2. **Podejście geometrycznego marginesu (Jądrowe):** *One-Class Support Vector Machine* (OC-SVM).

Modele trenowano **wyłącznie na stanie zdatności maszyny** (klasa negatywna `0`). Dobór hiperparametrów realizowano w oparciu o przeszukiwanie siatki (`ParameterGrid`) na wydzielonym zbiorze walidacyjnym z optymalizacją pod kątem maksymalizacji wskaźnika **F1-Score** dla klasy anomalii (`1`).

---

### Tabela Wyników Zbiorczych

| Zbiór Danych (Dataset) | Model | Optymalne Hiperparametry | F1-Score | ROC-AUC | Zwycięzca |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **NASA Bearing** <br> *(Run-to-failure, proces ciągły)* | Isolation Forest <br> **One-Class SVM** | `n_est=90, contam=0.10` <br> `kernel=sigmoid, nu=0.05, gamma=scale` | 0.9020 <br> **0.9444** | 0.9602 <br> **0.9899** | **One-Class SVM** <br> (+0.030 AUC) |
| **MAFAULDA** <br> *(Zmienna prędkość 12–60 Hz)* | Isolation Forest <br> **One-Class SVM** | `n_est=20, contam=0.10` <br> `kernel=rbf, nu=0.005, gamma=scale` | 0.8088 <br> **0.9846** | 0.8509 <br> **0.9902** | **One-Class SVM** <br> (+0.139 AUC) |
| **Paderborn University** <br> *(Rzeczywiste zmęczenie, Cross-bearing)* | **Isolation Forest** <br> One-Class SVM | `n_est=100, contam=0.10` <br> `kernel=rbf, nu=0.10, gamma=scale` | **0.9267** <br> 0.8421 | **0.9579** <br> 0.8340 | **Isolation Forest** <br> (+0.124 AUC) |

---

### Analiza Porównawcza i Wnioski Inżynierskie:

1. **Dominacja One-Class SVM w warunkach ciągłych i zmiennoobrotowych:**
   * **MAFAULDA (ROC-AUC = 0.9902, F1 = 0.9846):** OC-SVM z jądrem gaussowskim (**RBF**) zdeklasował algorytm drzewiasty. Zastosowanie jądra RBF pozwoliło na wyznaczenie gładkiej, nieliniowej hiperpłaszczyzny (zakrzywionego „tunelu”) w przestrzeni wielowymiarowej, idealnie odwzorowującej ciągłą zależność wibracji od prędkości obrotowej (`Rotation_Frequency`). Prostopadłe cięcia drzew w *Isolation Forest* okazały się zbyt zgrubne.
   * **NASA Bearing (ROC-AUC = 0.9899, F1 = 0.9444):** Zwycięstwo jądra **`sigmoid`** wynika z fizyki procesu degradacji — powolny rozwój usterki w czasie przypomina funkcję logistyczną (faza stabilna $\rightarrow$ punkt przegięcia $\rightarrow$ gwałtowne nasycenie).

2. **Przewaga Isolation Forest w warunkach uogólniania między maszynami (Cross-Entity):**
   * **Paderborn University (ROC-AUC = 0.9579 vs 0.8340):** W najtrudniejszym zbiorze, zawierającym naturalne uszkodzenia zmęczeniowe testowane na **fizycznie niewidocznym wcześniej łożysku** oraz w 4 różnych stanach obciążenia, *Isolation Forest* okazał się bezkonkurencyjny.
   * *Wyjaśnienie zjawiska:* Dane w Paderborn tworzą wielomodalne, rozproszone skupiska (wpływ różnych obciążeń i luzów montażowych). OC-SVM wykazał tendencję do nadmiernego dopasowania (ang. *overfitting*) do lokalnych klastrów stanu zdrowego, co przy przejściu na nowy egzemplarz łożyska generowało fałszywe alarmy. Drzewa losowe iForest wykazały znacznie wyższy stopień generalizacji.

3. **Wniosek ogólny dla systemów Predictive Maintenance:**
   * Wyniki potwierdzają tezę o braku uniwersalnego algorytmu nienadzorowanego (ang. *No Free Lunch Theorem*).
   * Do monitorowania maszyn o **zmiennych obrotach w ramach jednego stanowiska** rekomendowany jest **One-Class SVM (RBF)**.
   * Do wdrożeń flotowych wymagających **generalizacji na nowe, nieznane jednostki mechaniczne** zdecydowanie lepiej sprawdza się **Isolation Forest**.

## Wyniki Badań: 1D-CNN Autoencoder na Pełnym Widmie FFT

Kolejnym etapem badań była weryfikacja podejścia opartego na **uczeniu reprezentacji (Representation Learning)** z pominięciem ręcznej ekstrakcji cech (*Feature Engineering*). 

Zaprojektowano głęboki konwolucyjny autoenkoder 1D (**1D-CNN Autoencoder**) operujący bezpośrednio na znormalizowanym widmie amplitudowym FFT (pierwsze 1024 prążki częstotliwościowe, pasmo rezonansowe 0–2 kHz). Architektura wykorzystuje warstwy splotowe `Conv1d`, normalizację wsadową `BatchNorm1d`, aktywację `GELU` oraz redukcję wymiarowości za pomocą `MaxPool1d`. Dobór hiperparametrów (`learning_rate`, `hidden`, `batch_size`, `kernel_size`, `weight_decay`) realizowano z użyciem optymalizacji bayesowskiej (**Optuna**).

---

### Tabela Zbiorcza: Porównanie 1D-CNN z Wcześniejszymi Modelami

| Zbiór Danych (Dataset) | Format Wejścia | Model | Optymalne Parametry | ROC-AUC | Status Detekcji |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **NASA Bearing** | Cechy (4) <br> Cechy (4) <br> **Widmo FFT (1024)** | Isolation Forest <br> One-Class SVM <br> **1D-CNN Autoencoder** | `n_est=90, cont=0.10` <br> `kernel=sigmoid, nu=0.05` <br> `hidden=32, k=7, lr=1.6e-4` | 0.9602 <br> **0.9899** <br> **0.6733** | Bardzo słaba |
| **MAFAULDA** | Cechy (5) <br> Cechy (5) <br> **Widmo FFT (1024)** | Isolation Forest <br> One-Class SVM <br> **1D-CNN Autoencoder** | `n_est=20, cont=0.10` <br> `kernel=rbf, nu=0.005` <br> `hidden=8, k=5, lr=1.4e-4` | 0.8509 <br> **0.9902** <br> **0.4765** | Losowa (Brak detekcji) |
| **Paderborn University** | Cechy (6) <br> Cechy (6) <br> **Widmo FFT (1024)** | **Isolation Forest** <br> One-Class SVM <br> **1D-CNN Autoencoder** | `n_est=100, cont=0.10` <br> `kernel=rbf, nu=0.10` <br> `hidden=4, k=3, lr=3.1e-4` | **0.9579** <br> 0.8340 <br> **0.5550** | Bardzo słaba |

---

### Wnioski Badawcze i Fizykalna Interpretacja Porażki 1D-CNN na FFT:

Wyniki eksperymentu wykazały drastyczny spadek zdolności detekcji anomalii przez sieć 1D-CNN na surowym widmie częstotliwościowym (spadek ROC-AUC z ~0.95–0.99 do zaledwie 0.47–0.67). Analiza wibroakustyczna pozwoliła na zidentyfikowanie fundamentalnych przyczyn tego zjawiska:

1. **Utrata dziedziny czasu przez całkowanie Fouriera:**
   * Klasyczna Transformata Fouriera (FFT) zakłada stacjonarność sygnału (całkowanie po całym oknie czasowym). 
   * Uszkodzenia łożysk tocznych mają charakter **wybitnie niestacjonarny i impulsowy** (mikrosekundowe uderzenia elementów tocznych o defekty bieżni). 
   * FFT rozciera energię tych ostrych szpilek udarowych po całym paśmie częstotliwości, całkowicie niszcząc informację o ich przebiegu czasowym. 

2. **Rozmycie błędu rekonstrukcji (MSE) przez dominujący szum tła:**
   * W wektorze o długości 1024 punktów, usterka objawia się zaledwie kilkoma wąskimi prążkami harmonicznymi. Pozostałe ~990 punktów stanowi szum tła i harmoniczne pracy silnika, które w stanie zdrowym i uszkodzonym wyglądają niemal identycznie.
   * Średni błąd rekonstrukcji $\text{MSE} = \frac{1}{N}\sum(x - \hat{x})^2$ ulega uśrednieniu (rozmyciu) przez masę szumu tła, uniemożliwiając odróżnienie stanu normalnego od wczesnej awarii.

3. **Problem niestacjonarności obrotowej (Zbiór MAFAULDA):**
   * Najniższy wynik (AUC = 0.4765 – poziom losowej monety) odnotowano na zbiorze MAFAULDA. Wynika to z faktu, że przy zmiennej prędkości obrotowej (12–60 Hz) częstotliwości charakterystyczne uszkodzeń przesuwają się wzdłuż osi odciętych widma. Filtry splotowe 1D utraciły zdolność generalizacji wzorców przestrzennych, które nie były zablokowane w stałym punkcie częstotliwości.

4. **Nadrzędna rola inżynierii cech (Feature Engineering):**
   * Eksperyment dowiódł, że **sieci splotowe operujące na naiwnym widmie FFT nie są w stanie zastąpić wiedzy dziedzinowej inżyniera**. 
   * Celowana ekstrakcja parametrów czasowych (Kurtoza, Współczynnik Marginesu) oraz demodulacja obwiedniowa (**Transformata Hilberta**) dokonują wstępnej kondensacji kluczowej energii defektu, co pozwoliło modelom tabelarycznym (MLP, SVM, iForest) na osiągnięcie ponad 95% skuteczności.


## Wyniki Badań: 2D-CNN Autoencoder na Spektrogramach Czasowo-Częstotliwościowych (STFT)

Aby wyeliminować największą wadę klasycznego widma FFT (utratę informacji czasowej o wystąpieniu uderzeń), w kolejnym etapie wdrożono analizę **czasowo-częstotliwościową STFT (Krótkoczasową Transformatę Fouriera)**. 

Surowy sygnał wibracyjny z każdego pomiaru przekształcono w dwuwymiarowy obraz gęstości widmowej mocy (spektrogram) wyrażony w skali logarytmicznej (decybelowej $10\log_{10}$) w paśmie $0–5000\text{ Hz}$. Obrazy zasiliły głęboką sieć **2D-CNN Autoencoder** z warstwami `Conv2d`, redukcją wymiarowości `MaxPool2d` oraz rekonstrukcją poprzez interpolację dwuliniową (`Upsample`).

---

### Tabela Porównawcza: 1D-CNN (FFT) vs 2D-CNN (STFT) oraz Klasyczne ML

| Zbiór Danych (Dataset) | Najlepszy Klasyk ML / MLP | 1D-CNN (Widmo FFT) | **2D-CNN (Spektrogram STFT)** | Skok jakości (1D $\rightarrow$ 2D) |
| :--- | :---: | :---: | :---: | :---: |
| **NASA Bearing** | 0.9918 *(MLP)* | 0.6733 | **0.9960 (NOWY REKORD!)** | **+0.3227 AUC** |
| **MAFAULDA** | **0.9902** *(OC-SVM)* | 0.4765 | **0.9406** | **+0.4641 AUC** |
| **Paderborn University** | **0.9579** *(iForest)* | 0.5550 | **0.8183** | **+0.2633 AUC** |

---

### Kluczowe Wnioski Inżynierskie (STFT + 2D-CNN):

1. **Przełom reprezentacji 2D na NASA Bearing (ROC-AUC = 0.9960):**
   * Sieć 2D-CNN na spektrogramach pobiła wszystkie dotychczasowe modele (zarówno drzewiaste, SVM, jak i MLP na ręcznych cechach), osiągając niemal perfekcyjną separację **99.6%**.
   * Na obrazach STFT wczesne mikropęknięcia uwidoczniły się w postaci wyraźnego wzrostu energii w paśmie rezonansowym $4200–4800\text{ Hz}$ oraz pulsujących impulsów w osi czasu, co filtry splotowe `Conv2d` wykryły bez jakiegokolwiek ręcznego inżynierowania cech.

2. **Odzyskanie zdolności detekcji w zmiennych obrotach (MAFAULDA: 0.4765 $\rightarrow$ 0.9406):**
   * Tam, gdzie 1D-CNN na płaskim widmie FFT był całkowicie ślepy (wynik losowy), dodanie osi czasu pozwoliło 2D-CNN wyłapać strukturę przestrzenną uderzeń i osiągnąć znakomity wynik **0.9406 AUC**.

3. **Zasada nieoznaczoności czasowo-częstotliwościowej (eksperyment z oknem `nperseg`):**
   * Przeprowadzono badanie wrażliwości rozmiaru okna STFT na zbiorach MAFAULDA i Paderborn (`nperseg=256` vs `1024`).
   * Węższe okno czasowe (`nperseg=256`, wysoka rozdzielczość w czasie) zapewniło wyższą skuteczność detekcji ($0.9406$ vs $0.9352$ oraz $0.8183$ vs $0.7950$). Potwierdza to fizykę defektów łożyskowych: **krótkotrwałe, impulsowe uderzenia wymagają dużej precyzji w dziedzinie czasu**, a wydłużanie okna powoduje ich rozmycie.

4. **Złożoność zbioru Paderborn:**
   * Na zbiorze Paderborn (wysokie próbkowanie 64 kHz, testy *Cross-Bearing* i naturalne zmęczenie materiału) sieć 2D-CNN uzyskała solidne **0.8183 AUC**, jednak wyraźnie ustąpiła modelom opartym na dedykowanej analizie obwiedniowej Hilberta (**Isolation Forest = 0.9579**, **MLP = 0.9273**). Pokazuje to, że przy bardzo trudnych, zaszumionych uszkodzeniach zmęczeniowych ukierunkowana demodulacja sygnału wciąż przewyższa ogólne reprezentacje widmowe.

## Wyniki Badań: LSTM Autoencoder (Sekwencje Czasowe na STFT)

W ostatnim etapie badań przetestowano architekturę rekurencyjną **LSTM Autoencoder** z kompresją sekwencji w czasie typu *Seq2Seq* (`RepeatVector` w dekoderze). Model zasilano klatkami czasowymi spektrogramów STFT, co pozwoliło sieci analizować zależność ewolucji widma w czasie.

---

### Tabela Końcowa: Zestawienie Wszystkich Architektur w Projekcie

| Zbiór Danych (Dataset) | Isolation Forest | One-Class SVM | MLP Autoencoder | 1D-CNN (Widmo FFT) | 2D-CNN (STFT) | **LSTM Autoencoder (STFT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NASA Bearing** *(Run-to-failure)* | 0.9602 | 0.9899 | 0.9918 | 0.6733 | **0.9960 (Lider)** | **0.9940** |
| **MAFAULDA** *(Zmienne obroty)* | 0.8509 | **0.9902 (Lider)** | 0.9778 | 0.4765 | 0.9406 | **0.8829** |
| **Paderborn** *(Cross-Bearing)* | **0.9579 (Lider)** | 0.8340 | 0.9273 | 0.5550 | 0.8183 | **0.6563** |

---

### Wnioski Końcowe:
1. **NASA:** LSTM osiągnął wybitny wynik (**ROC-AUC = 0.9940**), potwierdzając zdolność do modelowania procesu ciągłej degradacji łożyska.
2. **MAFAULDA:** LSTM uzyskał **0.8829**, ustępując modelom 2D-CNN (0.9406) i OC-SVM (0.9902) przez fluktuacje wywołane zmienną prędkością obrotową.
3. **Paderborn:** Bardzo długa sekwencja kroków czasowych (1023 klatki) przy niskiej rozdzielczości pionowej utrudniła kompresję historii w wektorze ukrytym, co obniżyło wynik do **0.6563**.