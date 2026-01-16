import whisper
import torch
from whisper.utils import get_writer
from whisper.model import Whisper
import os

output_directory = "results"
archivo = "audio.mp4"

def check_path_exists():
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
        print(f"Carpeta {output_directory} ha sido creada!!!")
    
def setup_device() -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"The actual device ready to use is: {device}")
    return device

def load_model(device: str) -> Whisper:
    print(f"Cargando modelo en {device}")
    return whisper.load_model("large-v3", device=device)


def transcribe_file(model: Whisper):
    return model.transcribe(
        archivo,
        verbose=True,
        word_timestamps=True,
        language="es"
    )

def process_transcribe_files(formatos, options, result):
    for ext in formatos:
        writer = get_writer(ext, output_directory)
        writer(result, archivo, options)


def main():
    check_path_exists()
    device = setup_device()
    model: Whisper = load_model(device) # le pongo el tipo para tener autocompletado abajo

    print(f"Procesando {archivo} con timestamps por palabra:")
    result = transcribe_file(model)

    options = {
        "max_line_width": None,
        "max_line_count": None,
        "highlight_words": True # Esto hace que en los subtitulos resalte la palabra actual
    }

    formatos = ["json", "srt", "txt"]
    process_transcribe_files(formatos, options, result)

    print(f"Finalizadooooo, fijate en {output_directory} los resultados!!!")


if __name__ == "__main__":
    main()


