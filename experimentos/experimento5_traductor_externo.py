"""
Experimento 5. Comparacion con un traductor existente (Bing / respaldo Alibaba).
Mismo test.csv y mismas referencias que los demas experimentos.
Las traducciones se guardan en CSV conforme avanzan: si se interrumpe,
al volver a ejecutar continua donde se quedo.
"""
import sys
import os
import datetime
import time
import pandas as pd
import translators as ts

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.rutas import ruta
from src.metricas.calcular_metricas import calcular_bleu_chrf, guardar_resultados

NOMBRE_SISTEMA_EXTERNO = "Bing Translator (es->ru, via translators)"
FECHA_CONSULTA = datetime.date.today().isoformat()
RUTA_CACHE = ruta("experimentos", "registros", "experimento5_traducciones.csv")
RUTA_SALIDA = ruta("experimentos", "tablas", "experimento5.json")

PROVEEDORES = ["bing", "alibaba"]
ESPERAS = [3, 10]
PAUSA_ENTRE_PETICIONES = 0.6


def guardar_cache(df_test: pd.DataFrame, traducciones: list[str], ruta_csv: str) -> None:
    os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
    m = len(traducciones)
    df_out = pd.DataFrame({
        "es": df_test["es"].iloc[:m].tolist(),
        "referencia": df_test["ru"].iloc[:m].tolist(),
        "traduccion_externa": traducciones,
    })
    df_out.to_csv(ruta_csv, index=False)


def traducir_con_reintentos(texto: str):
    """
    Devuelve:
      - str traducido si tuvo exito
      - "" si el texto fuente esta vacio
      - None si fallo en todos los proveedores y reintentos
    """
    if not isinstance(texto, str):
        texto = "" if pd.isna(texto) else str(texto)

    texto_limpio = texto.strip()
    if not texto_limpio:
        return ""

    for proveedor in PROVEEDORES:
        for espera in ESPERAS:
            try:
                res = ts.translate_text(
                    texto_limpio,
                    translator=proveedor,
                    from_language="es",
                    to_language="ru",
                )
                if isinstance(res, str) and res.strip():
                    return res.strip()
                print(f"  respuesta vacia con {proveedor}, esperando {espera}s...")
            except Exception as e:
                print(f"  error con {proveedor} ({e.__class__.__name__}), reintento en {espera}s...")
            time.sleep(espera)

    return None


def main():
    test = pd.read_csv(ruta("datos_evaluacion", "test.csv"), keep_default_na=False)
    n = len(test)

    if "es" not in test.columns or "ru" not in test.columns:
        raise ValueError("El archivo test.csv debe contener las columnas 'es' y 'ru'.")

    traducciones: list[str] = []
    if os.path.exists(RUTA_CACHE):
        previas_df = pd.read_csv(RUTA_CACHE, keep_default_na=False)
        col = "traduccion_externa" if "traduccion_externa" in previas_df.columns else "traduccion_google"
        if col in previas_df.columns:
            traducciones = previas_df[col].astype(str).tolist()[:n]

    print(f"Cargadas previamente: {len(traducciones)}/{n}")

    bloqueado = False

    # 1. Reintentar filas vacias previas si el texto fuente si tiene contenido
    for i in range(len(traducciones)):
        es_vacia_cache = not traducciones[i].strip()
        fuente_tiene_texto = bool(str(test["es"].iloc[i]).strip())
        if es_vacia_cache and fuente_tiene_texto:
            print(f"Reintentando fila vacia previa en indice {i}...")
            res = traducir_con_reintentos(test["es"].iloc[i])
            if res is None:
                bloqueado = True
                break
            traducciones[i] = res
            guardar_cache(test, traducciones, RUTA_CACHE)
            time.sleep(PAUSA_ENTRE_PETICIONES)

    # 2. Continuar desde donde se quedo
    if not bloqueado:
        for i in range(len(traducciones), n):
            resultado = traducir_con_reintentos(test["es"].iloc[i])
            if resultado is None:
                print(
                    f"Bloqueo o fallo en la oracion {i + 1}/{n}. "
                    f"Progreso guardado en {RUTA_CACHE}. Vuelve a ejecutar mas tarde."
                )
                bloqueado = True
                break

            traducciones.append(resultado)
            guardar_cache(test, traducciones, RUTA_CACHE)

            if (i + 1) % 25 == 0 or (i + 1) == n:
                print(f"  Progreso: {i + 1}/{n}")

            time.sleep(PAUSA_ENTRE_PETICIONES)

    if bloqueado or len(traducciones) < n:
        guardar_cache(test, traducciones, RUTA_CACHE)
        print(f"Incompleto: {len(traducciones)}/{n} traducciones guardadas. Vuelve a ejecutar mas tarde.")
        return

    vacias = sum(1 for t in traducciones if not t.strip())
    if vacias:
        print(f"AVISO: {vacias} oraciones quedaron vacias (revisa si el texto original en 'es' tambien estaba vacio).")

    assert len(traducciones) == n, "Desalineacion hipotesis/referencia."

    os.makedirs(os.path.dirname(RUTA_SALIDA), exist_ok=True)
    metricas = calcular_bleu_chrf(traducciones, test["ru"].astype(str).tolist())
    metricas["sistema"] = NOMBRE_SISTEMA_EXTERNO
    metricas["fecha_consulta"] = FECHA_CONSULTA
    metricas["n_oraciones"] = n
    metricas["oraciones_vacias"] = vacias

    guardar_resultados(RUTA_SALIDA, metricas)
    print("Listo. Resultados guardados en:", RUTA_SALIDA)
    print(metricas)


if __name__ == "__main__":
    main()