#------------------------------------------------------------------------------------
# Tarea Práctica: Algoritmo EM para Mezcla Exponencial y Log-Normal
# Modelo para la vida útil de fusibles (fuses.csv)
# Adaptado por: Miguel Ángel Murillo Frías
# Fecha: 23 de septiembre de 2025
#------------------------------------------------------------------------------------

## 0. Limpiar el entorno y fijar la semilla para reproducibilidad
rm(list=ls())
set.seed(123) # Semilla para asegurar resultados consistentes

## 1. Cargar y preparar los datos
# Se asume que 'fuses.csv' está en el directorio de trabajo.
# Se utiliza el método de carga robusto que funcionó en la tarea anterior.
datos <- read.csv("fuses.csv", header = FALSE)
x <- datos[,1]
n <- length(x)

## 2. Inicialización de parámetros
# La tarea exige un punto de partida "razonable". Para ello, segmentamos los datos.
# Asumimos que los fusibles de "baja calidad" (Exponencial) tienen una vida útil
# corta (ej. < 1.5 años) y los "normales" (Log-Normal) una vida útil más larga.

umbral <- 1.5 # Umbral para la segmentación inicial
idx_exp <- which(x < umbral)   # Índices para la componente Exponencial
idx_lnorm <- which(x >= umbral) # Índices para la componente Log-Normal

# w: Proporción de fusibles de "baja calidad" en la segmentación inicial.
w <- length(idx_exp) / n

# lambda: El MLE para la tasa de una distribución exponencial es 1 / media.
lambda <- 1 / mean(x[idx_exp])

# mu y tau: Los MLEs para una distribución log-normal son la media y la desviación
# estándar de los datos transformados logarítmicamente.
mu <- mean(log(x[idx_lnorm]))
tau <- sd(log(x[idx_lnorm]))

# Imprimir valores iniciales para verificación
print("--- Valores Iniciales ---")
print(paste("w =", round(w, 4), "| lambda =", round(lambda, 4), "| mu =", round(mu, 4), "| tau =", round(tau, 4)))

## 3. Configuración del bucle del algoritmo EM
s <- 0             # Contador de iteraciones
sw <- FALSE        # Switch para controlar la convergencia
QQ <- -Inf         # Valor inicial de la función Q (log-verosimilitud esperada)
epsilon <- 1e-06   # Criterio de convergencia (un poco más estricto)

## 4. Bucle principal del algoritmo EM
while(!sw){
  
  #-------------------
  # PASO E (Expectation)
  #-------------------
  # Calcular las responsabilidades v_ik para cada observación i y componente k.
  # Componente 1: Exponencial(lambda)
  # Componente 2: Log-Normal(mu, tau)
  
  # Calcular las densidades de cada componente para todas las observaciones
  densidad_exp <- dexp(x, rate = lambda)
  densidad_lnorm <- dlnorm(x, meanlog = mu, sdlog = tau)
  
  # Numeradores para la regla de Bayes
  num_v1 <- w * densidad_exp
  num_v2 <- (1 - w) * densidad_lnorm
  
  # Denominador (probabilidad total de cada observación)
  denominador <- num_v1 + num_v2
  
  # Matriz de responsabilidades v
  v1 <- num_v1 / denominador
  v2 <- num_v2 / denominador
  
  #--------------------
  # PASO M (Maximization)
  #--------------------
  # Actualizar los parámetros w, lambda, mu, y tau maximizando la función Q.
  
  # Actualizar w: es el promedio de las responsabilidades de la componente 1
  w <- mean(v1)
  
  # Actualizar lambda: es el inverso de la media ponderada de x para la comp. 1
  lambda <- sum(v1) / sum(v1 * x)
  
  # Actualizar mu: es la media ponderada de log(x) para la comp. 2
  mu <- sum(v2 * log(x)) / sum(v2)
  
  # Actualizar tau: es la desviación estándar ponderada de log(x) para la comp. 2
  varianza_tau <- sum(v2 * (log(x) - mu)^2) / sum(v2)
  tau <- sqrt(varianza_tau)
  
  #-----------------------
  # Comprobación de Convergencia
  #-----------------------
  # Calcular el valor de la función Q (log-verosimilitud esperada completa)
  loglik_exp <- dexp(x, rate = lambda, log = TRUE)
  loglik_lnorm <- dlnorm(x, meanlog = mu, sdlog = tau, log = TRUE)
  
  # Manejar valores infinitos si alguna densidad es cero
  loglik_exp[is.infinite(loglik_exp)] <- -1e100
  loglik_lnorm[is.infinite(loglik_lnorm)] <- -1e100
  
  QQn <- sum(v1 * (log(w) + loglik_exp) + v2 * (log(1 - w) + loglik_lnorm))
  
  # Condición de parada
  if(abs(QQn - QQ) / abs(QQn) < epsilon){
    sw = TRUE
  }
  
  # Actualizar variables para la siguiente iteración
  QQ <- QQn
  s <- s + 1
  
  # Imprimir progreso
  print(paste("Iter:", s, " Q =", round(QQn, 4), " w =", round(w, 4), " lambda =", round(lambda, 4), " mu =", round(mu, 4), " tau =", round(tau, 4)))
}

## 5. Resultados Finales
# Imprimir las estimaciones finales redondeadas a dos decimales, como se solicita.
cat("\n--- Resultados Finales ---\n")
cat("El algoritmo convergió en", s, "iteraciones.\n\n")
cat("Estimaciones de Máxima Verosimilitud (redondeadas a 2 decimales):\n")
cat("w_hat     =", round(w, 2), "\n")
cat("lambda_hat =", round(lambda, 2), "\n")
cat("mu_hat     =", round(mu, 2), "\n")
cat("tau_hat    =", round(tau, 2), "\n")