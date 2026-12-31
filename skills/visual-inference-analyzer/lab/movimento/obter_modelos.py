"""Baixa os modelos do laboratório (todos Apache-2.0). Eles não vão para o repositório.

MediaPipe (Google) vem pelo registro npm; o YOLOX-Tiny (Megvii) vem da publicação oficial no GitHub.

Uso: python obter_modelos.py [PASTA]      (padrão: ./modelos)
Precisa do npm instalado. Cada arquivo é conferido por SHA-256 antes de ser aceito.
"""
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

MODELOS = {
    # nome local: (pacote, SHA-256, nome dentro do pacote)
    "hand_landmark_full.tflite": ("@mediapipe/hands@0.4.1675469240",
                                  "8c026882c9ec059ce0f8e75266bee5a9a23c341a40e0000df755374d3d1b9b68", "hand_landmark_full.tflite"),
    "pose_landmark_full.tflite": ("@mediapipe/pose@0.5.1675469404",
                                  "e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f", "pose_landmark_full.tflite"),
    "pose_landmark_heavy.tflite": ("@mediapipe/pose@0.5.1675469404",
                                   "59e42d71bcd44cbdbabc419f0ff76686595fd265419566bd4009ef703ea8e1fe",
                                   "pose_landmark_heavy.tflite"),
    "pose_detection.tflite": ("@mediapipe/pose@0.5.1675469404",
                              "a63c614bef30d35947f13be361820b1e4e3bec9cfeebf4d11216a18373108e85",
                              "pose_solution_packed_assets.data"),
}

DIRETOS = {
    "yolox_tiny.onnx": ("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
                        "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"),
}


def conferir(alvo: Path, esperado: str) -> bool:
    """True se o SHA-256 bate; senão, remove o arquivo."""
    if hashlib.sha256(alvo.read_bytes()).hexdigest() == esperado:
        print(f"ok {alvo}")
        return True
    alvo.unlink()
    print(f"{alvo.name}: SHA-256 diferente do esperado; arquivo removido.", file=sys.stderr)
    return False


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
        if not conferir(alvo, esperado):
            return 1
    for nome, (endereco, esperado) in DIRETOS.items():
        alvo = destino / nome
        if not alvo.is_file():
            urllib.request.urlretrieve(endereco, alvo)
        if not conferir(alvo, esperado):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(obter(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "modelos"))
