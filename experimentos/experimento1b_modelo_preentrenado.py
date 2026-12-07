"""
Experimento 1b. Modelo preentrenado original (sin ajuste fino).
Mismo test.csv y misma configuracion decoding_base.json que el Exp. 1.
Ejecutar: python experimentos/experimento1b_modelo_preentrenado.py
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import time
import pandas as pd

from src.rutas import ruta
from src.modelo.traductor import TraductorEsRu, ConfigDecodificacion
from src.metricas.calcular_metricas import calcular_bleu_chrf, guardar_resultados

MODELO_PREENTRENADO = "Helsinki-NLP/opus-mt-es-ru"


def main():
    test = pd.read_csv(ruta("datos_evaluacion", "test.csv"))
    with open(ruta("configs", "decoding_base.json")) as f:
        d = json.load(f)
    config = ConfigDecodificacion(
        num_beams=d["num_beams"],
        length_penalty=d["length_penalty"],
        repetition_penalty=d["repetition_penalty"],
        max_length=d["max_length"],
    )

    print(f"Usando modelo: {MODELO_PREENTRENADO}")
    traductor = TraductorEsRu(ruta_modelo=MODELO_PREENTRENADO)

    inicio = time.time()
    traducciones = traductor.traducir_lote(test["es"].tolist(), config)
    tiempo_total = time.time() - inicio

    assert len(traducciones) == len(test), "Desalineacion hipotesis/referencia."

    metricas = calcular_bleu_chrf(traducciones, test["ru"].tolist())
    metricas["tiempo_inferencia_segundos"] = tiempo_total
    metricas["n_oraciones"] = len(test)
    metricas["modelo_usado"] = MODELO_PREENTRENADO

    guardar_resultados(ruta("experimentos", "tablas", "experimento1_preentrenado.json"), metricas)
    pd.DataFrame({
        "es": test["es"], "referencia": test["ru"], "traduccion_preentrenado": traducciones
    }).to_csv(ruta("experimentos", "registros", "experimento1_preentrenado_traducciones.csv"), index=False)

    print(json.dumps(metricas, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()