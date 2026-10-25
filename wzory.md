# Wzory i znaczenie cech zbioru Paderborn

Dokument opisuje kolumny DataFrame’u `dataframe_features` tworzonego przez
`src/przygotowanie_danych/paderborn_prep.py`. Jeden wiersz odpowiada jednemu
plikowi pomiarowemu `.mat`. Wzory odzwierciedlają bieżącą implementację,
w tym stałą zabezpieczającą dzielenie $\varepsilon = 10^{-6}$.

## 1. Przygotowanie sygnału i oznaczenia

Z pliku odczytywany jest kanał `vibration_1`, a następnie sygnał jest
konwertowany do typu `float32`. Do obliczeń wybierane jest pierwsze
$N = 131\,072$ próbek. Krótsze sygnały są pomijane.
Częstotliwość próbkowania wynosi $f_s = 64\,000\ \mathrm{Hz}$, więc
analizowany fragment ma czas trwania $N/f_s = 2{,}048\ \mathrm{s}$.

Przed obliczeniem cech usuwany jest trend liniowy:

$$
x_n = s_n - (\hat{a}n + \hat{b}), \qquad n = 0,\ldots,N-1,
$$

gdzie $s_n$ to próbka wybranego fragmentu, a $\hat{a}$ i $\hat{b}$ są
współczynnikami prostej dopasowanej metodą najmniejszych kwadratów:

$$
(\hat{a},\hat{b}) =
\operatorname*{arg\,min}_{a,b}
\sum_{n=0}^{N-1}\left(s_n-(an+b)\right)^2.
$$

W dalszych wzorach $x_n$ oznacza sygnał **po usunięciu trendu**. Cechy
czasowe są liczone bez okna Hanna; okno jest stosowane wyłącznie przed FFT.

Pomocniczo definiujemy średnią i momenty centralne:

$$
\bar{x} = \frac{1}{N}\sum_{n=0}^{N-1}x_n,
\qquad
m_p = \frac{1}{N}\sum_{n=0}^{N-1}(x_n-\bar{x})^p.
$$

Symbol $U$ poniżej oznacza jednostkę amplitudy kanału wejściowego. Kod nie
przeprowadza kalibracji ani konwersji jednostek, więc nie przypisuje jej
automatycznie np. $\mathrm{m/s^2}$.

## 2. Cechy czasowe w DataFrame

### `RMS` — wartość skuteczna

$$
\mathrm{RMS} = \sqrt{\frac{1}{N}\sum_{n=0}^{N-1}x_n^2}.
$$

Określa ogólny poziom amplitudy drgań. Jej kwadrat jest średnim kwadratem
sygnału, czyli miarą jego intensywności. Jednostka: $U$.

### `Max_Amp` — maksymalna amplituda bezwzględna

$$
\mathrm{Max\_Amp} = \max_{0\leq n<N}|x_n|.
$$

Opisuje największe wychylenie od zera w analizowanym fragmencie,
niezależnie od jego znaku. Jest wrażliwa na pojedyncze impulsy.
Jednostka: $U$.

### `Crest_Factor` — współczynnik szczytu

$$
\mathrm{Crest\_Factor} =
\frac{\mathrm{Max\_Amp}}{\mathrm{RMS}+\varepsilon}.
$$

Porównuje największy pik z ogólnym poziomem drgań. Duża wartość wskazuje
na wyraźne piki względem wartości skutecznej, np. przy sygnale impulsowym.
Jest to nominalnie wielkość bezwymiarowa.

### `Shape_Factor` — współczynnik kształtu

$$
\mathrm{Shape\_Factor} =
\frac{\mathrm{RMS}}
{\frac{1}{N}\sum_{n=0}^{N-1}|x_n|+\varepsilon}.
$$

Porównuje wartość skuteczną ze średnią wartością bezwzględną sygnału.
Opisuje kształt rozkładu amplitud; większe wartości oznaczają silniejszy
udział dużych amplitud w RMS względem średniej wartości bezwzględnej.
Jest to nominalnie wielkość bezwymiarowa.

### `Margin_Factor` — współczynnik marginesu (clearance factor)

$$
\mathrm{Margin\_Factor} =
\frac{\mathrm{Max\_Amp}}
{\left(\frac{1}{N}\sum_{n=0}^{N-1}\sqrt{|x_n|}\right)^2+\varepsilon}.
$$

Porównuje największy pik z kwadratem średniej pierwiastków z wartości
bezwzględnych próbek. Jest miarą impulsowości sygnału, przydatną do
opisywania krótkich, dużych pików na tle pozostałych próbek.
Jest to nominalnie wielkość bezwymiarowa.

### `Skewness` — skośność

$$
\mathrm{Skewness} = \frac{m_3}{m_2^{3/2}}.
$$

Opisuje asymetrię rozkładu amplitud wokół średniej. Wartość dodatnia
oznacza przewagę prawego ogona rozkładu, ujemna — lewego, a wartość bliska
zeru sugeruje niewielką asymetrię. Jednostka: brak.

Wzór odpowiada `scipy.stats.skew(signal)` z domyślnym `bias=True`,
czyli bez korekcji obciążenia estymatora.

### `Kurtosis` — kurtoza nadmiarowa

$$
\mathrm{Kurtosis} = \frac{m_4}{m_2^2}-3.
$$

Opisuje udział skrajnych amplitud w rozkładzie. Dla rozkładu normalnego
teoretyczna kurtoza nadmiarowa wynosi $0$. Duża dodatnia wartość może
wskazywać na obecność silnych, sporadycznych impulsów. Jednostka: brak.

Kod używa `scipy.stats.kurtosis(signal, fisher=True)` z domyślnym
`bias=True`: odejmuje $3$ i nie stosuje korekcji obciążenia estymatora.
W przypadku zerowej wariancji skośność i kurtoza są nieokreślone;
funkcje SciPy mogą zwrócić `NaN`. Do ich wzorów kod nie dodaje
$\varepsilon$.

## 3. Widmo wykorzystywane do cech częstotliwościowych

Stosowane jest okresowe okno Hanna, odpowiadające domyślnemu
`get_window("hann", N)`:

$$
w_n = \frac{1}{2}\left(1-\cos\left(\frac{2\pi n}{N}\right)\right).
$$

Następnie obliczane są jednostronna transformata FFT, amplitudy i częstotliwości:

$$
X_k = \sum_{n=0}^{N-1}w_n x_n
e^{-j2\pi kn/N},
\qquad k=0,\ldots,N/2,
$$

$$
A_k = \frac{2|X_k|}{\sum_{n=0}^{N-1}w_n},
\qquad
f_k = \frac{k f_s}{N}.
$$

$j$ oznacza jednostkę urojoną, $A_k$ jest amplitudą danego prążka,
a $f_k$ — jego częstotliwością w hercach. Rozdzielczość częstotliwościowa
wynosi $\Delta f=f_s/N=0{,}48828125\ \mathrm{Hz}$.
Widmo zawiera $65\,537$ prążków, od $0$ do $32\,000\ \mathrm{Hz}$.

Powyższa normalizacja dokładnie odpowiada kodowi: mnożnik $2$ obejmuje
również prążek stały i prążek Nyquista. Nie zastosowano osobnego
skalowania tych dwóch prążków, spotykanego w standardowej normalizacji
jednostronnego widma amplitudowego.

### `Freq_Centroid` — środek ciężkości widma

$$
\mathrm{Freq\_Centroid} =
\frac{\sum_{k=0}^{N/2}f_k A_k}
{\sum_{k=0}^{N/2}A_k+\varepsilon}.
$$

Jest średnią częstotliwością ważoną amplitudami widma. Wzrost wartości
oznacza przesunięcie środka ciężkości widma w stronę wyższych
częstotliwości. Nie jest to częstotliwość największego piku.
Jednostka: $\mathrm{Hz}$.

### `Freq_RMS` — średniokwadratowa częstotliwość widma

$$
\mathrm{Freq\_RMS} =
\sqrt{
\frac{\sum_{k=0}^{N/2}f_k^2 A_k}
{\sum_{k=0}^{N/2}A_k+\varepsilon}
}.
$$

Jest pierwiastkiem ze średniego kwadratu częstotliwości ważonego
amplitudami. Ze względu na kwadrat częstotliwości silniej uwzględnia
wysokie częstotliwości niż centroid. Nie jest odchyleniem standardowym
częstotliwości wokół centroidu. Jednostka: $\mathrm{Hz}$.

**Ważne:** obie cechy widmowe używają wag $A_k$, a nie $A_k^2$.
Nie są więc liczone na podstawie widma mocy ani gęstości widmowej mocy.
Dodanie stałej $\varepsilon$ w mianownikach zabezpiecza dzielenie przez
zero, ale powoduje też niewielkie odstępstwo od definicji bez tej stałej,
szczególnie przy bardzo małych amplitudach.

## 4. Metadane i etykiety w DataFrame

Poniższe kolumny nie są cechami obliczanymi z próbek sygnału:

| Kolumna | Znaczenie i sposób wyznaczenia |
|---|---|
| `Filename` | Nazwa pliku pomiarowego wraz z rozszerzeniem. |
| `Rotation_Speed` | Pierwszy człon nazwy pliku bez rozszerzenia, rozdzielonej znakami `_`; kod warunków prędkości obrotowej, zapisany jako tekst. |
| `Torque` | Drugi człon nazwy; kod warunków momentu obrotowego, zapisany jako tekst. Jeśli go brak, `None`. |
| `Force` | Trzeci człon nazwy; kod warunków siły, zapisany jako tekst. Jeśli go brak, `None`. |
| `Bearing_Code` | Czwarty człon nazwy, np. `K001` lub `KA04`. Jeśli go brak, `"Unknown"`. |
| `Fault_Type` | Klasa wyznaczona z początku `Bearing_Code`, zgodnie z tabelą poniżej. |
| `Is_Normal` | Etykieta binarna: $1$ dla `Fault_Type = "Healthy"`, w przeciwnym razie $0$. |

Kod nie przelicza pól `Rotation_Speed`, `Torque` i `Force` na fizyczne
wartości prędkości, momentu ani siły — przechowuje człony nazwy pliku.

| Początek `Bearing_Code` | `Fault_Type` | Interpretacja |
|---|---|---|
| `K0` | `Healthy` | Łożysko zdrowe. |
| `KA` | `Outer_Race` | Uszkodzenie bieżni zewnętrznej. |
| `KI` | `Inner_Race` | Uszkodzenie bieżni wewnętrznej. |
| `KB` | `Combined` | Uszkodzenie łączone. |
| Inny | `Other` | Pozostały lub nierozpoznany kod. |

Etykieta `Is_Normal = 0` obejmuje także klasę `Other`, więc sama w sobie
nie stanowi potwierdzenia rozpoznanego uszkodzenia.

## 5. Wyniki zwracane poza DataFrame

Funkcja `create_full_dataset_for_bearing` zwraca także
`fft_feature_matrix` oraz `frequencies`. Pierwszy obiekt zawiera
amplitudy $A_k$ dla kolejnych pomiarów, a drugi wspólną oś $f_k$.
Nie są to dodatkowe kolumny `dataframe_features`.
