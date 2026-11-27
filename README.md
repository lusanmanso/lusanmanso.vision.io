> [!note] Datos de la práctica
> **Asignatura:**  [[Visión por Computador]] 
> **Grado:**  Doble Grado de Ingeniería del Software y Física Computacional
> **Práctica / Laboratorio:**  2
> **Título del trabajo:** Competición de CNNs 2026
> **Alumnos:**  
> **Profesor:** 
> **Fecha de entrega:** 

## Normas 
- Cada tipo de clasificación se considerará una categoría distinta. 
- Se puede reorganizar las imágenes, pero se debe entregar el conjunto organizado. 
- No se puede eliminar imágenes. 
- Se puede `data augmentation`, redimensionamiento y otras modificaciones.
- Usar [[StyleGAN2-ADA|PyTorch]]


## Pasos a Seguir 
1. [[#Entender el Dataset]]
2. Limpieza de datos
3. Probar diferentes clasificaciones 
4. Comporbar que no sobrentrenamiento
## Entender el Dataset
Primero tenemos que ver las características del dataset y que objetos usar. 

## Limpieza de Datos 

---

## Clasificadores 
Probamos varias formas de clasificar el dataset para ver cual da mejor resultados.

Pensando cuales nos haría llegar al objetivo más rápido, dedujimos que una clasificación binaria dará un valor mayor de F1 al tener que distinguir únicamente entre dos soluciones posibles. 

### Binarios
#### Figura vs Numerico
En este caso detectamos si la carta es una figura (`['jack', 'queen', 'king', 'joker']`) y si no es ninguna de figura entonces es una carta numérica. 

Se le ha aplicado filtros de sal y pimiento y otro de rotación. Después se entrenó el modelo con 20 epochs. De los 20 se completaron los 20 y dejo estas gráficas y estos resultados: 

<img width="1390" height="495" alt="image" src="https://github.com/user-attachments/assets/01f46d74-9397-4c31-9e6e-2400f6daecae" />
<img width="591" height="544" alt="image" src="https://github.com/user-attachments/assets/589c7710-4e03-4348-9ace-c6504ebcdb52" />

Precisión en el conjunto de prueba: 0.9849056603773585

F1 score en el conjunto de prueba: 0.9692307692307692

### Multiclase 

### Multietiqueta 

## Conclusiones 

