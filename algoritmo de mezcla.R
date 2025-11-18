#--------------------------------------------------------------------------
# Tarea Práctica: Algoritmo EM para Mezclas Cero-Infladas (VERSIÓN CORREGIDA)
# Adaptado por: Miguel Ángel Murillo Frías
# Fecha: 23 de septiembre de 2025
#--------------------------------------------------------------------------

## Limpiar el entorno y fijar la semilla para reproducibilidad
rm(list=ls())
set.seed(12345) # Semilla para asegurar resultados consistentes

## 1. Cargar los datos (CORREGIDO)
# La opción header = FALSE le dice a R que no hay encabezado en el archivo.
# Luego, extraemos la primera columna directamente con datos[,1].
datos <- read.csv("nestsize.csv", header = FALSE)
x <- datos[,1]
n <- length(x)     # Número de observaciones

## 2. Inicialización de parámetros
# La tarea pide un punto inicial razonable.
# w: Un buen inicio es la proporción de ceros observados en los datos.
# lambda: Un buen inicio es la media de las observaciones que no son cero.
w <- mean(x == 0)
lambda <- mean(x[x > 0])

# Imprimir valores iniciales para verificación
print(paste("Valor inicial de w:", round(w, 4)))
print(paste("Valor inicial de lambda:", round(lambda, 4)))

## 3. Configuración del bucle del algoritmo EM
s  = 0             # Contador de iteraciones
sw = FALSE         # Switch para controlar la convergencia
QQ = -Inf          # Valor inicial de la función Q (log-verosimilitud esperada)
QQ.out = NULL      # Vector para almacenar los valores de Q en cada iteración
epsilon = 10^(-5)  # Criterio de convergencia

## 4. Bucle principal del algoritmo EM
while(!sw){
  
  #-------------------
  # PASO E (Expectation)
  #-------------------
  v = array(0, dim=c(n, 2))
  idx_zero <- which(x == 0)
  prob_poisson_zero <- dpois(0, lambda)
  denom_zero <- w * 1 + (1 - w) * prob_poisson_zero
  
  v[idx_zero, 1] <- w / denom_zero
  v[idx_zero, 2] <- 1 - v[idx_zero, 1]
  
  idx_nonzero <- which(x > 0)
  v[idx_nonzero, 1] <- 0
  v[idx_nonzero, 2] <- 1
  
  #--------------------
  # PASO M (Maximization)
  #--------------------
  w <- mean(v[,1])
  lambda <- sum(v[,2] * x) / sum(v[,2])
  
  #-----------------------
  # Comprobación de Convergencia
  #-----------------------
  log_likelihood_poisson <- dpois(x, lambda, log = TRUE)
  log_likelihood_poisson[is.infinite(log_likelihood_poisson)] <- -1e100
  QQn <- sum(v[,1] * log(w) + v[,2] * (log(1-w) + log_likelihood_poisson))
  
  if(abs(QQn-QQ)/abs(QQn) < epsilon){
    sw = TRUE
  }
  
  QQ <- QQn
  QQ.out <- c(QQ.out, QQ)
  s <- s + 1
  
  print(paste("Iteración:", s, "  Q =", round(QQn, 4), "  w =", round(w, 4), "  lambda =", round(lambda, 4)))
}

## 5. Resultados Finales
cat("\n--- Resultados Finales ---\n")
cat("El algoritmo convergió en", s, "iteraciones.\n")
cat("Estimación de máxima verosimilitud para w (w_hat):", round(w, 2), "\n")
cat("Estimación de máxima verosimilitud para lambda (lambda_hat):", round(lambda, 2), "\n")