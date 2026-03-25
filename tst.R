# test-calculadora-vs-recalculadora-v2.R
# ============================================================================
# Compara la salida de funcion_calculadora_14_21 (consolidado_col) contra la
# salida de recalculadora_14_21 cuando NO se hacen cambios.
#
# Flujo en la app (r/main/app.R):
#   1. La app carga 3 parquets producidos por funcion_calculadora_14_21:
#      - consolidado_col_14_21.parquet  (el consolidado que se muestra)
#      - datos_credito_14_21.parquet    (datos de crédito)
#      - datos_garantias_14_21.parquet  (datos de garantías)
#   2. Cuando el usuario oprime "Recalcular", la app construye:
#      - datos_credito_con_parametros: datos_credito filtrado al asociado,
#        con los parámetros del UI aplicados (sin cambios = mismos valores),
#        sin la columna maximo_dias_atraso_por_linea_madre.
#      - datos_garantia_con_parametros: datos_garantias con las columnas
#        tipo_garantia_discreta, valor_avaluo y monto_gravamenes reemplazadas
#        por los valores del UI (que vienen del consolidado original).
#   3. Pasa ambos a recalculadora_14_21() (r/main/logic/recalculadora_14_21.R).
#   4. El resultado DEBE ser idéntico al consolidado original para todas las
#      columnas que se muestran en la interfaz.
#
# DIFERENCIAS CONOCIDAS (2 bugs restantes en la recalculadora):
#
#   1. intervenciones_asociado (recalculadora_14_21.R líneas 17-22):
#      Recalcula desde el subconjunto 14/21 en lugar de usar el valor
#      pre-computado sobre TODAS las normativas.
#      → Afecta: intervenciones_asociado, categoria_riesgo_nueva, estimacion_total.
#
#   2. dias_atraso para línea madre (recalculadora_14_21.R línea ~115):
#      Usa `max(maximo_dias_atraso_por_linea_madre, dias_atraso_credito)` en
#      lugar de solo `maximo_dias_atraso_por_linea_madre` como hace la calculadora.
#      → Afecta: dias_atraso (no mostrado), categoria_riesgo_nueva, estimacion_total.
# ============================================================================

library(testthat)
library(dplyr)
library(arrow)
library(tibble)
library(tidyr)
library(lubridate)
library(rlang)
library(purrr)
library(stringr)

# ─── Columnas mostradas en la app ────────────────────────────────────────────
# Extraídas de: ingreso_data_operacion.R, informacion_garantia.R,
#               estimacion_total.R, app.R
COLUMNAS_MOSTRADAS <- c(
  # Datos del asociado (app.R)
  "asociado", "identificacion", "nombre",
  "comportamiento_pago", "capacidad_pago",
  # Datos de la operación (ingreso_data_operacion.R)
  "codigo_operacion", "moneda", "saldo", "intereses_acumulados",
  "contingente", "cuentas_por_cobrar", "saldo_sujeto_estimacion",
  "segmentacion", "estado_alterno", "categoria_riesgo_nueva",
  "dias_atraso_credito", "intervenciones", "pago_consecutivo_especial",
  "intervenciones_asociado", "codigo_normativa",
  # Garantías (informacion_garantia.R, app.R)
  "tipo_garantia_discreta", "idgarantia", "valor_avaluo",
  "porcentaje_aceptacion", "monto_gravamenes", "porcentaje_responsabilidad",
  "mitigador_final", "monto_mitigador_total_operacion",
  # Estimación total (estimacion_total.R)
  "estimacion_total"
)

# ─── Cargar datos (mismos parquets que usa la app) ───────────────────────────
ruta_datos <- file.path(here::here(), "data")

consolidado_col <- read_parquet(file.path(ruta_datos, "consolidado_col_14_21.parquet"))
datos_credito   <- read_parquet(file.path(ruta_datos, "datos_credito_14_21.parquet"))
datos_garantias <- read_parquet(file.path(ruta_datos, "datos_garantias_14_21.parquet"))

# ─── Construir inputs como lo hace la app (sin cambios) ─────────────────────
# 1. datos_credito_con_parametros:
#    - Sin maximo_dias_atraso_por_linea_madre (la recalculadora lo recrea)
#    - Sin cambios en los valores (simula "no tocar nada" en el UI)
datos_credito_con_parametros <- datos_credito %>%
  select(-any_of("maximo_dias_atraso_por_linea_madre"))

# 2. datos_garantia_con_parametros:
#    - La app remueve tipo_garantia_discreta, valor_avaluo y monto_gravamenes
#      de datos_garantias, y los reemplaza con los valores del UI (que en el
#      caso "sin cambios" vienen del consolidado original).
#    - Reproducimos ese flujo: removemos las 3 columnas de datos_garantias
#      y las traemos de consolidado_col.
datos_garantia_con_parametros <- datos_garantias %>%
  mutate(idgarantia = ifelse(is.na(idgarantia), "NA", idgarantia)) %>%
  distinct() %>%
  select(-c("tipo_garantia_discreta", "valor_avaluo", "monto_gravamenes")) %>%
  left_join(
    consolidado_col %>%
      select(operacion, idgarantia, tipo_garantia_discreta, valor_avaluo, monto_gravamenes) %>%
      distinct(),
    by = c("operacion", "idgarantia")
  )

# ─── Cargar y ejecutar la recalculadora original ────────────────────────────
source(file.path(here::here(), "r/main/logic/recalculadora_14_21.R"), local = FALSE)

if (!exists("recalculadora_14_21")) {
  stop("No se pudo cargar la función recalculadora_14_21")
}

cat("Ejecutando recalculadora sin cambios...\n")
suppressWarnings({
  resultado_recalc <- recalculadora_14_21(datos_credito_con_parametros,
                                           datos_garantia_con_parametros)
})
consolidado_recalc <- resultado_recalc$consolidado_recalculado
cat("Recalculadora lista:", nrow(consolidado_recalc), "filas\n")

# ─── Alinear ambos dataframes para comparación fila a fila ───────────────────
# El consolidado_col tiene valor_actualizado (que no sale de la recalculadora)
# y la recalculadora produce valor_avaluo. Seleccionamos solo columnas comunes.
common_cols <- intersect(names(consolidado_col), names(consolidado_recalc))
calc_s   <- consolidado_col    %>% select(all_of(common_cols)) %>% arrange(codigo_operacion, idgarantia)
recalc_s <- consolidado_recalc %>% select(all_of(common_cols)) %>% arrange(codigo_operacion, idgarantia)


# ==============================================================================
# 1. Misma dimensión
# ==============================================================================
test_that("Calculadora y recalculadora producen la misma cantidad de filas", {
  expect_equal(nrow(calc_s), nrow(recalc_s),
               info = paste("Filas calc:", nrow(calc_s),
                            "Filas recalc:", nrow(recalc_s)))
})


# ==============================================================================
# 2. Claves coinciden
# ==============================================================================
test_that("Las claves (codigo_operacion, idgarantia) coinciden exactamente", {
  expect_equal(calc_s$codigo_operacion, recalc_s$codigo_operacion)
  expect_equal(calc_s$idgarantia, recalc_s$idgarantia)
})


# ==============================================================================
# 3. COINCIDENCIA EXACTA de todas las columnas mostradas en la app
#    Este es el test principal. Cuando NO se hacen cambios, el usuario debe
#    ver exactamente los mismos valores en la tabla original y la recalculada.
# ==============================================================================
test_that("Todas las columnas mostradas en la app coinciden EXACTAMENTE", {

  columnas_presentes <- intersect(COLUMNAS_MOSTRADAS, names(calc_s))
  fallos <- character(0)

  for (col in columnas_presentes) {
    v_calc   <- calc_s[[col]]
    v_recalc <- recalc_s[[col]]

    # Contar diferencias (NA == NA se considera coincidencia)
    if (is.numeric(v_calc)) {
      n_diff <- sum(abs(v_calc - v_recalc) > 0, na.rm = TRUE) +
                sum(is.na(v_calc) != is.na(v_recalc))
    } else {
      n_diff <- sum(v_calc != v_recalc, na.rm = TRUE) +
                sum(is.na(v_calc) != is.na(v_recalc))
    }

    if (n_diff > 0) {
      fallos <- c(fallos, sprintf("%s: %d diferencias (%.2f%%)",
                                  col, n_diff, n_diff / nrow(calc_s) * 100))
    }
  }

  # ── Escribir parquet con filas que tienen diferencias ──────────────────────
  # Identifica qué filas difieren en AL MENOS una columna mostrada
  fila_tiene_diff <- rep(FALSE, nrow(calc_s))
  cols_diff_por_fila <- rep("", nrow(calc_s))

  for (col in columnas_presentes) {
    v_calc   <- calc_s[[col]]
    v_recalc <- recalc_s[[col]]

    if (is.numeric(v_calc)) {
      diff_mask <- (abs(v_calc - v_recalc) > 0 & !is.na(v_calc) & !is.na(v_recalc)) |
                   (is.na(v_calc) != is.na(v_recalc))
    } else {
      diff_mask <- (v_calc != v_recalc & !is.na(v_calc) & !is.na(v_recalc)) |
                   (is.na(v_calc) != is.na(v_recalc))
    }
    diff_mask[is.na(diff_mask)] <- FALSE

    fila_tiene_diff <- fila_tiene_diff | diff_mask

    # Acumular los nombres de las columnas que difieren para cada fila
    cols_diff_por_fila <- if_else(
      diff_mask,
      if_else(cols_diff_por_fila == "", col, paste0(cols_diff_por_fila, ",", col)),
      cols_diff_por_fila
    )
  }

  n_filas_diff <- sum(fila_tiene_diff)
  cat("\nFilas con al menos una diferencia en columnas mostradas:", n_filas_diff,
      "de", nrow(calc_s), "\n")

  if (n_filas_diff > 0) {
    # Construir dataframe: columnas_que_difieren + TODAS las columnas del original + TODAS las del recalculado
    df_orig   <- calc_s[fila_tiene_diff, ] %>%
      rename_with(~ paste0("orig__", .x))
    df_recalc <- recalc_s[fila_tiene_diff, ] %>%
      rename_with(~ paste0("recalc__", .x))

    reporte <- bind_cols(
      tibble(columnas_con_diferencia = cols_diff_por_fila[fila_tiene_diff]),
      df_orig,
      df_recalc
    )

    ruta_reporte <- file.path(here::here(), "data", "reporte_diferencias_calc_vs_recalc.parquet")
    write_parquet(reporte, ruta_reporte)
    cat("Reporte escrito en:", ruta_reporte, "\n")
    cat("Columnas:", ncol(reporte), "| Filas:", nrow(reporte), "\n")
  }

  expect_equal(length(fallos), 0,
               info = paste("Columnas mostradas con diferencias:\n ",
                            paste(fallos, collapse = "\n  ")))
})


# ==============================================================================
# 4. Coincidencia exacta columna por columna (tests individuales)
#    Cada columna mostrada tiene su propio test para identificar fácilmente
#    cuáles fallan.
# ==============================================================================

# --- Helper: compara una columna ---
compara_columna_exacta <- function(col) {
  if (!col %in% names(calc_s) || !col %in% names(recalc_s)) return(-1)
  v_calc   <- calc_s[[col]]
  v_recalc <- recalc_s[[col]]
  if (is.numeric(v_calc)) {
    n_diff <- sum(abs(v_calc - v_recalc) > 0, na.rm = TRUE) +
              sum(is.na(v_calc) != is.na(v_recalc))
  } else {
    n_diff <- sum(v_calc != v_recalc, na.rm = TRUE) +
              sum(is.na(v_calc) != is.na(v_recalc))
  }
  n_diff
}

test_that("asociado coincide exactamente", {
  expect_equal(compara_columna_exacta("asociado"), 0)
})

test_that("identificacion coincide exactamente", {
  expect_equal(compara_columna_exacta("identificacion"), 0)
})

test_that("nombre coincide exactamente", {
  expect_equal(compara_columna_exacta("nombre"), 0)
})

test_that("comportamiento_pago coincide exactamente", {
  expect_equal(compara_columna_exacta("comportamiento_pago"), 0)
})

test_that("capacidad_pago coincide exactamente", {
  expect_equal(compara_columna_exacta("capacidad_pago"), 0)
})

test_that("codigo_operacion coincide exactamente", {
  expect_equal(compara_columna_exacta("codigo_operacion"), 0)
})

test_that("codigo_normativa coincide exactamente", {
  expect_equal(compara_columna_exacta("codigo_normativa"), 0)
})

test_that("moneda coincide exactamente", {
  expect_equal(compara_columna_exacta("moneda"), 0)
})

test_that("saldo coincide exactamente", {
  expect_equal(compara_columna_exacta("saldo"), 0)
})

test_that("intereses_acumulados coincide exactamente", {
  expect_equal(compara_columna_exacta("intereses_acumulados"), 0)
})

test_that("contingente coincide exactamente", {
  expect_equal(compara_columna_exacta("contingente"), 0)
})

test_that("cuentas_por_cobrar coincide exactamente", {
  expect_equal(compara_columna_exacta("cuentas_por_cobrar"), 0)
})

test_that("saldo_sujeto_estimacion coincide exactamente", {
  expect_equal(compara_columna_exacta("saldo_sujeto_estimacion"), 0)
})

test_that("segmentacion coincide exactamente", {
  expect_equal(compara_columna_exacta("segmentacion"), 0)
})

test_that("estado_alterno coincide exactamente", {
  expect_equal(compara_columna_exacta("estado_alterno"), 0)
})

test_that("dias_atraso_credito coincide exactamente", {
  expect_equal(compara_columna_exacta("dias_atraso_credito"), 0)
})

test_that("intervenciones coincide exactamente", {
  expect_equal(compara_columna_exacta("intervenciones"), 0)
})

test_that("pago_consecutivo_especial coincide exactamente", {
  expect_equal(compara_columna_exacta("pago_consecutivo_especial"), 0)
})

test_that("tipo_garantia_discreta coincide exactamente", {
  expect_equal(compara_columna_exacta("tipo_garantia_discreta"), 0)
})

test_that("idgarantia coincide exactamente", {
  expect_equal(compara_columna_exacta("idgarantia"), 0)
})

test_that("valor_avaluo coincide exactamente", {
  expect_equal(compara_columna_exacta("valor_avaluo"), 0)
})

test_that("porcentaje_aceptacion coincide exactamente", {
  expect_equal(compara_columna_exacta("porcentaje_aceptacion"), 0)
})

test_that("monto_gravamenes coincide exactamente", {
  expect_equal(compara_columna_exacta("monto_gravamenes"), 0)
})

test_that("porcentaje_responsabilidad coincide exactamente", {
  expect_equal(compara_columna_exacta("porcentaje_responsabilidad"), 0)
})

test_that("mitigador_final coincide exactamente", {
  expect_equal(compara_columna_exacta("mitigador_final"), 0)
})

test_that("monto_mitigador_total_operacion coincide exactamente", {
  expect_equal(compara_columna_exacta("monto_mitigador_total_operacion"), 0)
})

# --- Columnas con bugs conocidos (estos tests FALLARÁN hasta corregir) ---

test_that("intervenciones_asociado coincide exactamente", {
  expect_equal(compara_columna_exacta("intervenciones_asociado"), 0)
})

test_that("categoria_riesgo_nueva coincide exactamente", {
  expect_equal(compara_columna_exacta("categoria_riesgo_nueva"), 0)
})

test_that("estimacion_total coincide exactamente", {
  expect_equal(compara_columna_exacta("estimacion_total"), 0)
})


# ==============================================================================
# 5. Aumentar dias_atraso → aumenta categoria_riesgo y estimacion
#    Si aumento mora de una operación, la categoría de riesgo no puede bajar
#    y la estimación no puede disminuir.
# ==============================================================================
test_that("Aumentar dias_atraso produce categoria_riesgo >= original y estimacion >= original", {

  # Seleccionar operaciones con mora baja y sin cobro judicial
  ops_baja_mora <- datos_credito %>%
    filter(dias_atraso_credito <= 30,
           estado_alterno != "ESTA EN COBRO JUDICIAL") %>%
    distinct(codigo_operacion) %>%
    head(5)

  skip_if(nrow(ops_baja_mora) == 0, "No hay operaciones con mora baja para probar")

  for (op in ops_baja_mora$codigo_operacion) {
    # Crear copia con +31 días de atraso
    datos_mod <- datos_credito_con_parametros %>%
      mutate(dias_atraso_credito = if_else(
        codigo_operacion == op,
        dias_atraso_credito + 31L,
        dias_atraso_credito
      ))

    suppressWarnings({
      res_mod <- recalculadora_14_21(datos_mod, datos_garantia_con_parametros)
    })
    cons_mod <- res_mod$consolidado_recalculado

    filas_orig <- consolidado_recalc %>%
      filter(codigo_operacion == op) %>%
      arrange(idgarantia)
    filas_mod <- cons_mod %>%
      filter(codigo_operacion == op) %>%
      arrange(idgarantia)

    # categoria_riesgo_nueva no puede bajar
    expect_true(
      all(filas_mod$categoria_riesgo_nueva >= filas_orig$categoria_riesgo_nueva,
          na.rm = TRUE),
      info = paste("Op", op, ": cat modificada debe ser >= cat original")
    )

    # estimacion_total no puede bajar (sum por operación)
    est_orig <- sum(filas_orig$estimacion_total, na.rm = TRUE)
    est_mod  <- sum(filas_mod$estimacion_total, na.rm = TRUE)
    expect_gte(est_mod, est_orig,
               label = paste("Op", op, ": estimacion total mod >= original"))
  }
})


# ==============================================================================
# 6. Cobro judicial → categoría 8 en ambas fuentes
# ==============================================================================
test_that("Cobro judicial produce cat 8 tanto en calculadora como recalculadora", {

  cobro_calc <- calc_s %>%
    filter(estado_alterno == "ESTA EN COBRO JUDICIAL",
           !is.na(categoria_riesgo_nueva))

  if (nrow(cobro_calc) > 0) {
    expect_true(all(cobro_calc$categoria_riesgo_nueva == 8),
                info = "Calculadora: cobro judicial → cat 8")
  }

  cobro_recalc <- recalc_s %>%
    filter(estado_alterno == "ESTA EN COBRO JUDICIAL",
           !is.na(categoria_riesgo_nueva))

  if (nrow(cobro_recalc) > 0) {
    expect_true(all(cobro_recalc$categoria_riesgo_nueva == 8),
                info = "Recalculadora: cobro judicial → cat 8")
  }
})


# ==============================================================================
# 7. Estimaciones no negativas
# ==============================================================================
test_that("estimacion_total >= 0 en calculadora y recalculadora", {
  expect_true(all(calc_s$estimacion_total >= 0, na.rm = TRUE))
  expect_true(all(recalc_s$estimacion_total >= 0, na.rm = TRUE))
})


# ==============================================================================
# 8. Reporte diagnóstico (siempre pasa, imprime detalle)
# ==============================================================================
test_that("Reporte de concordancia de columnas mostradas", {

  columnas_presentes <- intersect(COLUMNAS_MOSTRADAS, names(calc_s))

  cat("\n══════════════════════════════════════════════════════════════\n")
  cat("  REPORTE: Concordancia calculadora vs recalculadora\n")
  cat("  (solo columnas mostradas en la app)\n")
  cat("══════════════════════════════════════════════════════════════\n\n")

  perfectas <- character(0)
  con_diffs <- character(0)

  for (col in columnas_presentes) {
    v1 <- calc_s[[col]]
    v2 <- recalc_s[[col]]

    ambos_na <- is.na(v1) & is.na(v2)
    ambos_ok <- !is.na(v1) & !is.na(v2)

    if (is.numeric(v1)) {
      val_match <- sum(abs(v1[ambos_ok] - v2[ambos_ok]) == 0)
    } else {
      val_match <- sum(v1[ambos_ok] == v2[ambos_ok])
    }

    n_coinciden <- val_match + sum(ambos_na)
    n_diffs <- nrow(calc_s) - n_coinciden
    pct <- round(n_coinciden / nrow(calc_s) * 100, 2)

    if (n_diffs == 0) {
      perfectas <- c(perfectas, col)
    } else {
      con_diffs <- c(con_diffs,
                     sprintf("  %-40s %6d diffs  (%6.2f%% concordancia)", col, n_diffs, pct))
    }
  }

  cat("✔ Columnas idénticas (", length(perfectas), "/", length(columnas_presentes), "):\n")
  cat("  ", paste(perfectas, collapse = ", "), "\n\n")

  if (length(con_diffs) > 0) {
    cat("✘ Columnas con diferencias (", length(con_diffs), "):\n")
    cat(paste(con_diffs, collapse = "\n"), "\n")
  }

  cat("\n══════════════════════════════════════════════════════════════\n\n")
  expect_true(TRUE)
})
