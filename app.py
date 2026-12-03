import sys
from pathlib import Path

# Il pacchetto è installato in modalità editable tramite un file .pth. Su macOS, se il progetto è
# sincronizzato con iCloud, quel file può diventare nascosto e Python 3.12 lo ignora: aggiungere
# src/ al percorso rende l'avvio indipendente dall'ambiente.
SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finale_nazionale_ai2b_contest.dashboard import main  # noqa: E402

main()
