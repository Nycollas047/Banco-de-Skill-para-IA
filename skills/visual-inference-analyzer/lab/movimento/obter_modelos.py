"""Baixa os modelos do laboratório (Apache-2.0) e a malha do manequim (CC0). Eles não vão para o repositório.

MediaPipe (Google) vem pelo registro npm; o YOLOX-Tiny (Megvii) vem da publicação oficial no GitHub, e a WHENet (Huawei, BSD-3), do repositório dos autores.

Uso: python obter_modelos.py [PASTA]      (padrão: ./modelos)
Precisa do npm instalado. Cada arquivo é conferido por SHA-256 antes de ser aceito.
"""
import hashlib
import json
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

# rosto: pedaços (início, fim) de um arquivo que junta vários modelos
PEDACOS = {
    "face_attention.tflite": ("883b7411747bac657c30c462d305d312e9dec6adbf8b85e2f5d8d722fca9455d", 0, 2495952),
    "face_landmark.tflite": ("c603fa6149219a3e9487dc9abd7a0c24474c77263273d24868378cdf40aa26d1", 2495952, 3737848),
    "face_detection_short_range.tflite": ("3bc182eb9f33925d9e58b5c8d59308a760f4adea8f282370e428c51212c26633", 3757224, 3986256),
}
PACOTE_DO_ROSTO = ("@mediapipe/face_mesh@0.4.1633559619", "face_mesh_solution_packed_assets.data")

DIRETOS = {
    "yolox_tiny.onnx": ("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx",
                        "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"),
}

# giro da cabeça (Huawei, BSD-3-Clause), preso a um commit; vira whenet.onnx aqui mesmo
DIRETOS["whenet.h5"] = ("https://raw.githubusercontent.com/Ascend-Research/HeadPoseEstimation-WHENet/a0d7bdfb5e2ac97ae6b0ae3eef79fdcf4075ab82/WHENet.h5",
                        "8f8bcf924447f7126666cf2c725a633ec2b9ae06afa4699064d3242a02401f59")

# malha humana do manequim (`--desenho malha`): só dados CC0 do MPFB, presos a um commit; o código GPL dele não entra
MPFB = "https://raw.githubusercontent.com/makehumancommunity/mpfb2/113dd36d0fc07068651ce4a9b12e9afd437e0f8e/"
DIRETOS.update({
    "base.obj": (MPFB + "src/mpfb/data/3dobjs/base.obj",
                 "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c"),
    "rig.game_engine.json": (MPFB + "src/mpfb/data/rigs/standard/rig.game_engine.json",
                             "b324ddb4b707721c19630bfadb87c3e3b38eed3b6e4590bb3cead43ea918f799"),
    "weights.game_engine.json": (MPFB + "src/mpfb/data/rigs/standard/weights.game_engine.json",
                                 "9f4a773e74ce5ba08415b4f30070338e9f75bae5971b5075b10cd6b9caa58473"),
    "LICENSE.ASSETS.md": (MPFB + "LICENSE.ASSETS.md",
                          "f6089cba01cb570a24712b41ab8a586ccd3cc5ef53dc266ca50b95c288956d2c"),
})

# formas de expressão do rosto do manequim (CC0, MakeHuman/MPFB), presas a um commit; a lista com os SHA-256 fica ao lado
EXPRESSOES = "https://raw.githubusercontent.com/makehumancommunity/mpfb2/3f068e5f1ee406e3b9db20d8b28562c130a66d52/src/mpfb/data/targets/expression/units/"
DIRETOS.update({f"expressoes/{n.replace('/', '.')}.target.gz": (f"{EXPRESSOES}{n}.target.gz", sha) for n, sha in
                json.loads((Path(__file__).parent / "expressoes_sha256.json").read_text()).items()})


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
    if any(not (destino / n).is_file() for n in PEDACOS):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([npm, "pack", PACOTE_DO_ROSTO[0], "--silent"], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
            with tarfile.open(next(Path(tmp).glob("*.tgz"))) as arquivo:
                dados = arquivo.extractfile(f"package/{PACOTE_DO_ROSTO[1]}").read()
        for nome, (_, a, b) in PEDACOS.items():
            (destino / nome).write_bytes(dados[a:b])
    for nome, (esperado, _, _) in PEDACOS.items():
        if not conferir(destino / nome, esperado):
            return 1
    for nome, (endereco, esperado) in DIRETOS.items():
        alvo = destino / nome
        alvo.parent.mkdir(exist_ok=True)
        if not alvo.is_file():
            urllib.request.urlretrieve(endereco, alvo)
        if not conferir(alvo, esperado):
            return 1
    if not (destino / "whenet.onnx").is_file():
        try:
            import rede_cabeca
            rede_cabeca.converter(destino / "whenet.h5", destino / "whenet.onnx")
        except ImportError as e:                                       # opcional: sem ela a cabeça sai só pelas orelhas
            print(f"whenet.onnx não foi feito (falta {e.name}). Para a cabeça mais precisa: pip install onnx h5py e rode de novo.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(obter(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "modelos"))
