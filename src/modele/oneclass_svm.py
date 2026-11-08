import pandas as pd
from sklearn.svm import OneClassSVM

def oneclass_svm(kernel_type: str, gamma: float, nu: float, df:pd.DataFrame) -> OneClassSVM:
    """
    Ta funkcja zwraca obiekt One-Class SVM z podanymi parametrami:
        - kernel_type (raczej padnie na RBM ale sprawdzimy to jescze)
        - gamma (jak bardzo dopasowany jest balon do danych)
        - nu (granica obszaru objętego przez SVM)
        - df (DataFrame z danymi do nakarmienia SVM)
    """
    model = OneClassSVM(kernel=kernel_type, gamma=gamma, nu=nu)
    model.fit(df)
    return model