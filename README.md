# Rotating Machinery Early Anomaly Detection

Projekt dotyczy wczesnego wykrywania anomalii w pracy maszyn wirnikowych z wykorzystaniem metod sztucznej inteligencji i sygnałów drganiowych. Głównym celem jest nauczenie modelu wzorca poprawnej, zdrowej pracy łożyska, a następnie wykrywanie odchyleń na podstawie błędu rekonstrukcji sygnału lub widma.

Planowane zbiory danych:

- NASA IMS Bearing;
- MaFaulDa/MFPT;
- Paderborn University Bearing Data Centre.

Każdy zbiór może mieć inną częstotliwość próbkowania, liczbę kanałów, długość pomiarów, warunki pracy i sposób opisu uszkodzeń. Dlatego parametry specyficzne dla zbioru powinny być ustawiane jawnie, zamiast zakładać, że konfiguracja NASA pasuje bezpośrednio do pozostałych zbiorów.

## Current approach

Obecny prototyp jest nienadzorowanym detektorem anomalii uczonym wyłącznie na danych zdrowych:

```text
sygnał drganiowy
    -> podział pomiaru na okna
    -> usunięcie średniej sygnału
    -> okno Hanna
    -> jednostronne amplitudowe widmo FFT
    -> skalowanie dopasowane do zdrowych widm
    -> konwolucyjny autoenkoder 1D
    -> błąd rekonstrukcji
    -> wynik anomalii i próg alarmowy
```

W eksperymencie NASA Set 1 pojedynczy rekord zawiera 20 480 próbek zebranych z częstotliwością 20 kHz. Przy `window_size = 2048` i `hop_size = 1024` rekord jest dzielony na nakładające się okna. Każde widmo zawiera `window_size / 2 = 1024` wartości amplitudy, więc wejście do CNN ma kształt:

```text
(batch, channels, length) = (batch, 1, 1024)
```

Domyślnie używany jest indeks kanału `4`, czyli piąta kolumna pliku. W dokumentacji NASA jest to kanał 5 i pierwszy kanał pomiarowy łożyska 3. Indeksy kanałów w kodzie są liczone od zera, natomiast nazwy plików artefaktów i opis datasetu używają numeracji od jedynki.

## Konfiguracja danych i eksperymentu

Główne klasy konfiguracyjne znajdują się w [src/model_nasa_bearing/config.py](src/model_nasa_bearing/config.py). Są to niemutowalne dataclasses, więc ich wartości ustawia się przy tworzeniu obiektu albo przez zmianę wartości domyślnych w tym pliku.

### `SpectrumConfig`

`SpectrumConfig` opisuje sposób zamiany sygnału czasowego na dane wejściowe modelu:

| Parametr | Wartość domyślna | Znaczenie |
| --- | ---: | --- |
| `fs` | `20_000` | Częstotliwość próbkowania w Hz. Powinna odpowiadać rzeczywistej częstotliwości danego zbioru; w obecnym kodzie jest przechowywana jako informacja konfiguracyjna. |
| `window_size` | `2048` | Liczba próbek w jednym oknie FFT. Wpływa na rozdzielczość częstotliwościową i długość wejścia modelu. |
| `hop_size` | `1024` | Przesunięcie między kolejnymi oknami. Wartość mniejsza od `window_size` powoduje nakładanie się okien. |
| `channel_index` | `4` | Indeks kolumny sygnału odczytywanej z pliku, liczony od zera. |

Właściwość `n_bins` jest wyliczana jako `window_size // 2` i określa liczbę zwracanych dodatnich binów FFT. Przy domyślnym rozmiarze okna daje 1024 biny. Przed FFT kod usuwa średnią z każdego okna i stosuje okno Hanna, aby ograniczyć składową stałą oraz przeciek widma.

Przykład definicji tej konfiguracji:

```python
@dataclass(frozen=True)
class SpectrumConfig:
    fs: int = 20_000
    window_size: int = 2048
    hop_size: int = 1024
    channel_index: int = 4

    @property
    def n_bins(self) -> int:
        return self.window_size // 2
```

`@dataclass(frozen=True)` automatycznie tworzy konstruktor, a `frozen=True` uniemożliwia przypadkową zmianę parametrów w trakcie eksperymentu. Dzięki temu model i preprocessing korzystają z tych samych, stabilnych ustawień. `window_size` definiuje długość analizowanego fragmentu, `hop_size` przesunięcie między fragmentami, a `channel_index` wskazuje kolumnę sygnału. Właściwość `n_bins` nie jest wpisywana ręcznie: wynika z rozmiaru FFT i dzięki temu zmienia się automatycznie po zmianie `window_size`.

### `TrainingConfig`

`TrainingConfig` przechowuje parametry uczenia autoenkodera i wyznaczania progu:

| Parametr | Wartość domyślna | Znaczenie |
| --- | ---: | --- |
| `healthy_file_count` | `151` | Liczba początkowych plików traktowanych jako zdrowy zbiór treningowy. |
| `val_file_count` | `30` | Liczba plików przeznaczonych na walidację. |
| `epochs` | `50` | Maksymalna liczba epok uczenia. |
| `patience` | `10` | Cierpliwość early stopping, czyli liczba epok bez poprawy przed zatrzymaniem. |
| `batch_size` | `32` | Liczba przykładów przetwarzanych w jednej paczce. |
| `learning_rate` | `1e-3` | Krok aktualizacji wag optymalizatora. |
| `bottleneck` | `32` | Rozmiar wektora reprezentacji latentnej autoenkodera. |
| `treshold_percentile` | `99.0` | Percentyl używany do wyznaczania progu na podstawie wyników. Nazwa pola zawiera istniejącą literówkę `treshold`; należy zachować ją przy odwołaniach do tego pola. |

Wartość `healthy_file_count` jest szczególnie istotna dla detekcji wczesnych anomalii: dane użyte do uczenia powinny obejmować wyłącznie okres zdrowej pracy. Dla MaFaulDa i Paderborn nie należy bezrefleksyjnie pozostawiać wartości NASA, ponieważ trzeba ją dopasować do dostępnych rekordów i warunków pracy.

### `PathsConfig`

`PathsConfig` określa lokalizacje danych oraz katalog zapisu wyników:

| Parametr/metoda | Wartość domyślna | Znaczenie |
| --- | --- | --- |
| `dataset_dir` | katalog NASA `1st_test/1st_test` | Katalog zawierający pliki pomiarowe NASA IMS. Jest obecnie zapisany jako ścieżka absolutna zależna od komputera autora. |
| `output_dir` | `artifacts` | Katalog na wytrenowane modele, skalery, metadane i wykresy. |
| `model_file(channel_index)` | `model_channel_N.pt` | Nazwa pliku modelu dla kanału, gdzie `N = channel_index + 1`. |
| `scaler_file(channel_index)` | `scaler_channel_N.gz` | Nazwa skalera zapisanego dla konkretnego kanału. |
| `meta_file(channel_index)` | `meta_channel_N.json` | Nazwa pliku z metadanymi eksperymentu dla kanału. |
| `failure_curve_file(channel_index)` | `failure_curve_chN.png` | Nazwa wykresu krzywej wyników dla kanału. |

Rozdzielenie artefaktów według kanału zapobiega nadpisywaniu modelu i skalera, gdy trenowane są osobne modele dla wielu czujników. Dla innych zbiorów danych `dataset_dir` powinien wskazywać właściwy katalog, a sposób odczytu plików może wymagać osobnego adaptera.

### `bearing_data.py`

Plik [src/model_nasa_bearing/bearing_data.py](src/model_nasa_bearing/bearing_data.py) nie przechowuje wartości konfiguracyjnych, lecz implementuje ich wykorzystanie w potoku danych:

- `BearingFileIndex(root)` przyjmuje katalog pomiarów, wyszukuje pliki o nazwach w formacie `YYYY.MM.DD.HH.MM.SS` lub z rozszerzeniem `.txt`, a następnie sortuje je chronologicznie;
- `SignalLoader(channel_index)` wybiera jedną kolumnę sygnału z tabeli rozdzielanej tabulatorem; `channel_index` jest indeksem od zera;
- `SpectrumExtractor(config)` korzysta z `window_size` i `hop_size`, tworzy okno Hanna, usuwa średnią z każdego fragmentu i oblicza amplitudę dodatniej połowy FFT;
- `transform()` zwraca macierz widm, po jednym wierszu na okno sygnału;
- `transform_many()` łączy widma z wielu sygnałów;
- `BearingSpectrumDataset(paths, channel_index, spectrum_config)` łączy wyszukiwanie plików, wczytywanie wskazanego kanału i ekstrakcję FFT w jedno API;
- `build_from_files()` buduje dane z podanej listy plików, a `build_from_file()` przetwarza jeden plik.

Ważne: `BearingSpectrumDataset` otrzymuje `channel_index` osobno, mimo że `SpectrumConfig` także zawiera pole o tej nazwie. W obecnej implementacji wybór kanału jest wykonywany przez argument konstruktora datasetu. Przed rozszerzeniem projektu na MaFaulDa i Paderborn warto ujednolicić ten interfejs albo przygotować osobne klasy loaderów, ponieważ zbiory różnią się formatem, kanałami i częstotliwościami próbkowania.

#### Wyszukiwanie plików pomiarowych

```python
def files(self) -> list[Path]:
    files = [
        f for f in sorted(self.root.iterdir())
        if f.is_file() and self._PATTERN.match(f.name)
    ]
    if not files:
        raise RuntimeError(f"Nie znaleziono plików pomiarowych w {self.root}")
    return files
```

Funkcja przechodzi po zawartości katalogu, sortuje ścieżki i pozostawia tylko pliki zgodne ze wzorcem nazwy NASA IMS. Sortowanie leksykalne działa tu jak sortowanie chronologiczne, ponieważ elementy daty i czasu mają stałą długość. Sprawdzenie pustego wyniku jest ważne: bez niego dalszy pipeline mógłby rozpocząć trening na pustych danych i zgłosić błąd dopiero w mniej zrozumiałym miejscu.

#### Wczytywanie wybranego kanału

```python
def load(self, path: Path) -> np.ndarray:
    df = pd.read_csv(path, sep="\t", header=None)
    return df[self.channel_index].to_numpy(dtype=np.float32)
```

NASA zapisuje próbki wielu kanałów w kolumnach rozdzielonych tabulatorem. `header=None` oznacza, że pierwszy wiersz również jest daną, a nie nazwą kolumny. `self.channel_index` wybiera jeden kanał, a konwersja do `float32` ogranicza pamięć potrzebną podczas treningu. Dla innego datasetu ta funkcja może wymagać zmiany, jeśli dane są zapisane w innym formacie lub kanały mają inne znaczenie.

#### Podział sygnału i obliczenie FFT

```python
def transform(self, signal: np.ndarray) -> np.ndarray:
    n = self.config.window_size
    hop = self.config.hop_size
    spectra = []

    for start in range(0, len(signal) - n + 1, hop):
        chunk = signal[start:start + n].astype(np.float64)
        chunk = chunk - chunk.mean()
        y = fft(chunk * self._window)
        amps = (2.0 / (n * self._window_mean)) * np.abs(y[: n // 2])
        spectra.append(amps.astype(np.float32))

    return np.asarray(spectra, dtype=np.float32)
```

Kolejne iteracje wybierają okna o długości `window_size`, przesuwając początek o `hop_size`. Zakres pętli ma postać `range(0, len(signal) - n + 1, hop)`, ponieważ ostatni poprawny początek okna musi spełniać warunek `start + n <= len(signal)`. Gdyby użyć `range(0, len(signal), hop)`, ostatnia iteracja mogłaby pobrać krótszy fragment, którego nie da się poprawnie pomnożyć przez okno Hanna o długości `n` ani porównać z pozostałymi widmami. `+ 1` kompensuje wyłączną górną granicę funkcji `range`, dzięki czemu okno zaczynające się dokładnie na ostatniej możliwej pozycji zostaje uwzględnione.

Przy długości sygnału `20480`, `n = 2048` i `hop = 1024` początki okien to `0, 1024, 2048, ..., 18432`, czyli 19 okien. Okna zachodzą na siebie w 50%, ponieważ `hop` jest połową `window_size`. Nakładanie zwiększa liczbę przykładów treningowych i zmniejsza ryzyko pominięcia krótkiego impulsu uszkodzenia, ale powoduje też większą zależność między sąsiednimi przykładami.

Odjęcie średniej usuwa składową stałą, która mogłaby zdominować niskie częstotliwości. Mnożenie przez okno Hanna ogranicza przeciek widma, czyli rozlewanie energii sygnału na sąsiednie częstotliwości. FFT zamienia sygnał czasowy na opis częstotliwościowy, a `y[: n // 2]` zachowuje dodatnią połowę widma potrzebną dla rzeczywistego sygnału.

Wzór `amps = (2.0 / (n * self._window_mean)) * np.abs(...)` normalizuje moduł FFT do amplitudy sygnału:

1. FFT zwraca sumę próbek, dlatego dzielenie przez `n` skaluje wynik względem długości okna;
2. okno Hanna zmniejsza średnią skuteczną amplitudę próbek, dlatego dzielenie przez `self._window_mean` kompensuje wpływ tego okna;
3. mnożenie przez `2.0` przelicza amplitudę jednostronnego widma, ponieważ dla rzeczywistego sygnału energia jest symetrycznie rozłożona w dodatniej i ujemnej połowie widma.

W kodzie występuje iloczyn `n * self._window_mean`, a nie suma. `n` to liczba próbek okna, natomiast `self._window_mean` to średnia wartości okna Hanna. Dla `n = 2048` średnia okna jest bliska `0.5`, więc mianownik kompensuje zarówno długość FFT, jak i osłabienie wprowadzone przez okno. Współczynnik `2.0` nie powinien być stosowany bezpośrednio do składowej stałej DC ani do częstotliwości Nyquista, ale aktualny fragment pomija końcowy bin Nyquista przez `y[: n // 2]`; DC jest wyzerowane przez wcześniejsze odjęcie średniej.

W aktualnym pliku źródłowym znajduje się `np.assarray`; poprawna nazwa funkcji NumPy to `np.asarray`, pokazana w przykładzie powyżej. Bez tej poprawki wykonanie `transform()` zakończy się błędem `AttributeError`.

#### Połączenie wszystkich etapów

```python
def build_from_files(self, files: Iterable[Path]) -> np.ndarray:
    signals = [self._loader.load(f) for f in files]
    return self._extractor.transform_many(signals)
```

Ta funkcja realizuje przejście od listy plików do macierzy widm. Najpierw każdy plik jest wczytywany z wybranego kanału, następnie `transform_many()` przetwarza sygnały na okna FFT i łączy wyniki. Otrzymana macierz może zostać przekazana do skalera i autoenkodera. Taki podział na loader i extractor ułatwia późniejsze dodanie osobnych adapterów dla MaFaulDa i Paderborn.

#### Nazwy plików wynikowych

```python
def model_file(self, channel_index: int) -> Path:
    return self.output_dir / f"model_channel_{channel_index + 1}.pt"
```

Kod zapisuje model w katalogu `output_dir` i dodaje numer kanału do nazwy pliku. `channel_index + 1` służy wyłącznie do nazwy czytelnej dla człowieka: kod wybiera kanał od zera, natomiast użytkownicy zwykle numerują kanały od jedynki. Analogiczne metody tworzą ścieżki dla skalera, metadanych i wykresu krzywej uszkodzenia.

## Model

`src/model_nasa_bearing/autoencoder.py` defines a 1D convolutional autoencoder:

- encoder: `Conv1d(1, 16)` -> pooling -> `Conv1d(16, 32)` -> pooling -> `Conv1d(32, 64)` -> pooling;
- latent representation: 32 values;
- decoder: linear expansion, upsampling and convolution back to one channel;
- output activation: `Sigmoid`.

The model is trained to reconstruct healthy spectra with mean squared error (MSE). At inference time, spectra that differ from the learned healthy pattern should produce a larger reconstruction error.

## Current scripts

### `nasa_bearing_model.py`

Trains eight independent autoencoders, one for each sensor channel in NASA Set 1, using the first `151` files as the healthy training period. Each scaler is fitted only on the corresponding channel's healthy spectra. The script exports:

- `model_autoencoder_channel_1.pt` through `model_autoencoder_channel_8.pt`;
- `scaler_channel_1.gz` through `scaler_channel_8.gz`.

The channel number is part of each filename, so models for different sensors do not overwrite one another.

The training script currently uses DirectML when available through `torch_directml`.

### `verify_nn.py`

Runs the exported model over all NASA Set 1 files. For every file it:

1. computes an error for each FFT window generated by the current preprocessing (19 windows with the default NASA parameters);
2. uses the 95th percentile of the ten window errors as the file score;
3. plots the score over the complete experiment;
4. calculates a healthy baseline threshold as `mean + 3 * standard deviation` over the first 151 files.

The threshold is a baseline for the current experiment. It is not yet a statistically validated production alarm threshold.

### `xai_analysis.py`

Loads the last NASA record, processes all windows generated by the current preprocessing, selects the window with the largest reconstruction error, and plots:

- the measured spectrum;
- the reconstructed spectrum;
- the absolute reconstruction residual;
- theoretical bearing fault frequencies.

The DC bin at 0 Hz is excluded when reporting the largest residual frequency because the signal mean is removed before the FFT.

## Running the current pipeline

Run commands from `src/model_nasa_bearing`, so that the exported model and scaler are found:

```powershell
..\..\venv\Scripts\python.exe .\nasa_bearing_model.py
..\..\venv\Scripts\python.exe .\verify_nn.py
..\..\venv\Scripts\python.exe .\xai_analysis.py
```

The model must be trained before running verification or XAI analysis.

## Important interpretation limits

The NASA Set 1 documentation states that failures occurred in bearing 3 (channels 5 and 6) and bearing 4 (channels 7 and 8). The current experiment uses channel 5 (`CHANNEL_INDEX = 4`) to investigate bearing 3. The other sensor axis and bearing 4 still require separate experiments.

To investigate bearing 3, use channel index `4` consistently in both training and analysis. To investigate bearing 4, use channel index `6`. A separate model and scaler should be trained for each sensor channel or bearing unless a multi-channel model is deliberately designed.

The current result is an anomaly score, not a diagnosis. A high score indicates a deviation from the learned healthy spectra; it does not prove whether the cause is an inner-race, outer-race, rolling-element, or another fault.

## Next steps

1. Make the dataset and channel selection configurable instead of changing constants manually.
2. Train and evaluate separate models for NASA bearing 3 and bearing 4 failure channels.
3. Compare healthy scores with late-life scores and quantify false alarms.
4. Add temporal alarm confirmation, for example requiring several consecutive threshold crossings.
5. Validate thresholds on a held-out healthy period rather than selecting them from the same data used for training.
6. Report precision, recall, false alarm rate, and detection lead time using the documented failure times.
7. Add preprocessing adapters for MFPT/MaFaulDa and Paderborn, preserving their sampling rates, channels, operating conditions, and labels.
8. Compare FFT features with STFT or envelope-spectrum features for early impulsive faults.
9. Add a second-stage fault classifier only after the anomaly detector is validated.
10. Test deployment constraints for the TorchScript/C++ inference path.

## Recommended evaluation principle

For each dataset, train the autoencoder only on data known or assumed to be healthy. Use labels and documented failure information only for evaluation unless a supervised classifier is intentionally being built. Keep preprocessing, sensor selection, operating condition, thresholding, and metrics explicit so that results from NASA, MFPT/MaFaulDa, and Paderborn can be compared fairly.
