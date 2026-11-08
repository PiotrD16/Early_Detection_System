## Wyniki Eksperymentów: Baseline Model (Isolation Forest)

W pierwszym etapie badań przetestowano klasyczny algorytm uczenia nienadzorowanego **Isolation Forest** jako punkt odniesienia (ang. *Baseline*) dla zaawansowanych architektur sieci neuronowych. 

Wszystkie modele były trenowane **wyłącznie na danych ze stanu zdatności maszyny** (ang. *One-Class / Semi-supervised Anomaly Detection*). Dobór hiperparametrów (`n_estimators`, `contamination`) realizowano automatycznie z wykorzystaniem dedykowanego zbioru walidacyjnego i optymalizacji metryki **F1-Score**.

### Tabela Wyników Zbiorczych

| Zbiór Danych (Dataset) | Warunki Pracy Maszyny | Badany Typ Uszkodzenia | Liczba Cech | Optymalne Parametry | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **NASA Bearing** | Stała prędkość (~2000 RPM), stałe obciążenie | Naturalne wykruszenie bieżni zewnętrznej (*Run-to-failure*) | 4 | `n_est=90, contam=0.10` | **0.9020** | **0.9602** |
| **MAFAULDA** | Zmienna prędkość (12–60 Hz), stan laboratoryjny | Uszkodzenia łożysk / niewyważenie masy | 5 | `n_est=20, contam=0.10` | **0.8088** | **0.8509** |
| **Paderborn University** | **Zmienne obroty (900/1500 RPM) i zmienne obciążenie** | Naturalne zmęczenie materiału (*Cross-bearing validation*) | 6 | `n_est=100, contam=0.10` | **0.9267** | **0.9579** |

---

### Kluczowe Wnioski Inżynierskie:

1. **NASA Bearing (ROC-AUC = 0.960):**
   * Model bezbłędnie zidentyfikował punkt początkowy degradacji łożyska w okolicach 530. pliku pomiarowego, na długo przed gwałtownym wzrostem ogólnej energii drgań (RMS).
   * Zastosowanie wektora cech `[RMS, Kurtosis, Skewness, Freq_Centroid]` zapewniło wysoką separowalność rozwijającej się wady.

2. **MAFAULDA (ROC-AUC = 0.851, F1 = 0.809):**
   * Zbiór charakteryzuje się trudnymi warunkami ze względu na szeroki zakres prędkości roboczych (12–60 Hz). Wprowadzenie `Rotation_Frequency` do wektora cech pozwoliło zamortyzować wpływ prędkości obrotowej na poziom wibracji.
   * Schodkowy profil krzywej ROC wynika z małej liczności próbek referencyjnych w klasie negatywnej (tylko 49 nagrań stanu zdrowego).

3. **Paderborn University (ROC-AUC = 0.958, F1 = 0.927):**
   * Największy sukces badawczy: model przetestowano w warunkach **Cross-Bearing** (test na fizycznie innym łożysku niewidocznym podczas treningu) w obecności **zmiennych prędkości obrotowych (900 i 1500 RPM) oraz zmiennego obciążenia**.
   * Zastosowanie zaawansowanych cech wibrodiagnostycznych — **Kurtozy z obwiedni Hilberta (`Hilbert_Kurtosis`)** oraz **Współczynnika energii pasma wysokiej częstotliwości (`HF_Energy`)** — umożliwiło detekcję rzeczywistych, zaszumionych uszkodzeń zmęczeniowych materiału bez generowania fałszywych alarmów.