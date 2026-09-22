import scipy.io
from pathlib import Path
import numpy as np

# Znajdź pierwszy plik .mat w K001
BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR.parent.parent / "datasets" / "Paderborn" / "K001"
mat_files = list(file_path.glob("**/*.mat"))

if mat_files:
    print(f"Badam struktury w pliku: {mat_files[0].name}")
    mat = scipy.io.loadmat(mat_files[0])
    
    # Główna struktura ma taką samą nazwę jak plik (bez rozszerzenia)
    main_struct = mat[mat_files[0].stem]
    
    # Funkcja do wypisywania pól struktury MATLABa
    def inspect_struct(struct, indent=0):
        if struct.dtype.names is not None:
            for name in struct.dtype.names:
                try:
                    sub_elem = struct[name][0, 0]
                    print("  " * indent + f"Pole: {name}, Typ: {type(sub_elem)}, Rozmiar/Shape: {getattr(sub_elem, 'shape', sub_elem.size if hasattr(sub_elem, 'size') else 'brak')}")
                    # Jeśli to kolejna struktura, wejdź głębiej
                    if isinstance(sub_elem, np.ndarray) and sub_elem.dtype.names is not None:
                        inspect_struct(sub_elem, indent + 1)
                except Exception as e:
                    # Czasami wymiary są inne niż [0,0]
                    pass

    inspect_struct(main_struct)
else:
    print("Brak plików mat!")