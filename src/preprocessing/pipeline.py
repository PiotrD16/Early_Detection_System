from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import numpy as np

def get_pipeline() -> Pipeline:
    """
    Tworzy preprocessing z obecnie dwoma procesami:
        a) uzupełnia brakujące wartości (NaN) wykorzystując medianę,
        b) skaluje dane używając StandardScaler (średnia/odchylenie_standardowe)
    """
    return Pipeline([
        ("imputer", SimpleImputer(missing_values=np.nan, strategy='median')),
        ("scaler", StandardScaler())
    ])