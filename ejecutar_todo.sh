#!/bin/zsh
# Ejecuta el notebook completo sin que el Mac se suspenda y guarda la salida en un log.
# Uso: ./ejecutar_todo.sh   (dura alrededor de 1 h 40 min)
cd "$(dirname "$0")" || exit 1
if [ ! -f resultados/v2_fbeta/test.json ]; then
    echo "Falta resultados/v2_fbeta/: es la copia de la versión 2 que usa la tabla comparativa." >&2
    exit 1
fi
LOG="ejecucion_$(date +%Y%m%d_%H%M).log"
echo "Inicio: $(date)" > "$LOG"
caffeinate -dimsu .venv/bin/python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 proyecto_manzanas.ipynb >> "$LOG" 2>&1
CODIGO=$?
echo "Fin: $(date)  exit=$CODIGO" >> "$LOG"
exit $CODIGO
