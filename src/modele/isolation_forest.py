import pandas as pd

from sklearn.ensemble import IsolationForest

def isolation_forest(
        df: pd.DataFrame, contamination: float = 0.2, n_estimators: int = 100,
        random_state: int = 42, n_jobs: int = -1) -> IsolationForest:

    """Zwraca obiekt IsolationForest z dopasowanymi parametrami:
        - df - to czym karmimy model,
        - contamination - przewidywany odsetek wartosci anomalii
        - n_estimators - ilosc oceniajacych
        - n_jobs - ile rdzeni wykorzystac do obliczen
    """

    if df is None or df.empty:
        raise ValueError("DataFrame doesn't exist or is empty")
    if contamination < 0 or contamination > 1:
        raise ValueError("Contamination must be between 0 and 1")
    if n_estimators < 0 or isinstance(n_estimators, int):
        raise ValueError("n_estimators must be a positive integer")
    if random_state < 0 or isinstance(random_state, int):
        raise ValueError("random_state must be a positive integer")
    if n_jobs < 0 or isinstance(n_jobs, int):
        raise ValueError("n_jobs must be a positive integer")

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        n_jobs=n_jobs,
        random_state=random_state
    )

    model.fit(df)

    return model