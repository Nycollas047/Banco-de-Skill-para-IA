"""Baixa os modelos de rastreio (Apache-2.0, Google MediaPipe) pelo registro npm. Eles não vão para o repositório.

Uso: python obter_modelos.py [PASTA]      (padrão: ./modelos)
Precisa do npm instalado. Cada arquivo é conferido por SHA-256 antes de ser aceito.
"""
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

MODELOS = {
    # nome local: (pacote, SHA-256, nome dentro do pacote)
    "hand_landmark_full.tflite": ("@mediapipe/hands@0.4.1675469240",
                                  "8c026882c9ec059ce0f8e75266bee5a9a23c341a40e0000df755374d3d1b9b68", "hand_landmark_full.tflite"),
    "pose_landmark_full.tflite": ("@mediapipe/pose@0.5.1675469404",
                                  "e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f", "pose_landmark_full.tflite"),
    "pose_detection.tflite": ("@mediapipe/pose@0.5.1675469404",
                              "a63c614bef30d35947f13be361820b1e4e3bec9cfeebf4d11216a18373108e85",
                              "pose_solution_packed_assets.data"),
}


def obter(destino: Path) -> int:
    npm = shutil.which("npm")
    if not npm:
        print("npm não encontrado. Instale o Node.js ou copie os .tflite para a pasta.", file=sys.stderr)
        return 1
    destino.mkdir(parents=True, exist_ok=True)
    for nome, (pacote, esperado, no_pacote) in MODELOS.items():
        alvo = destino / nome
        if not alvo.is_file():
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run([npm, "pack", pacote, "--silent"], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
                with tarfile.open(next(Path(tmp).glob("*.tgz"))) as arquivo:
                    alvo.write_bytes(arquivo.extractfile(f"package/{no_pacote}").read())
        achado = hashlib.sha256(alvo.read_bytes()).hexdigest()
        if achado != esperado:
            alvo.unlink()
            print(f"{nome}: SHA-256 diferente do esperado; arquivo removido.", file=sys.stderr)
            return 1
        print(f"ok {alvo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(obter(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "modelos"))
