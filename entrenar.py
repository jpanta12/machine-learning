import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import seaborn as sns
import cv2
import os

# --- 1. CONFIGURACIÓN ---
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUTA_DATASET = './dataset_latas/train'
BATCH_SIZE = 8
LR = 0.001
EPOCHS = 15
NOMBRE_MODELO = "modelo_resnet_latas.pth"

# Pesos para la función de pérdida (Castigamos más el error en Defectos)
# Asumiendo 0=Defecto, 1=OK
PESOS_CLASES = torch.tensor([3.0, 1.0]).to(DISPOSITIVO)

print(f"🔬 Iniciando Entrenamiento Científico en: {DISPOSITIVO}")

# --- 2. PREPARACIÓN DE DATOS ---
promedio = [0.485, 0.456, 0.406]
desviacion = [0.229, 0.224, 0.225]

# Transformaciones con Data Augmentation
transformaciones_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(promedio, desviacion)
])

transformaciones_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(promedio, desviacion)
])

if not os.path.exists(RUTA_DATASET):
    print("❌ Error: No encuentro el dataset.")
    exit()

dataset_completo = datasets.ImageFolder(root=RUTA_DATASET, transform=transformaciones_train)
clases_nombres = dataset_completo.classes  # Ej: ['defecto', 'ok']
print(f"📂 Clases: {dataset_completo.class_to_idx}")

train_size = int(0.8 * len(dataset_completo))
val_size = len(dataset_completo) - train_size
train_set, val_set = random_split(dataset_completo, [train_size, val_size])
val_set.dataset.transform = transformaciones_val  # Aplicar transform simple a validación

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

# --- 3. MODELO (Transfer Learning) ---
modelo = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
num_ftrs = modelo.fc.in_features
modelo.fc = nn.Linear(num_ftrs, 2)
modelo = modelo.to(DISPOSITIVO)

criterio = nn.CrossEntropyLoss(weight=PESOS_CLASES)
optimizador = optim.SGD(modelo.parameters(), lr=LR, momentum=0.9)

# --- 4. BUCLE DE ENTRENAMIENTO CON HISTORIAL ---
historial = {'loss_train': [], 'acc_train': [], 'loss_val': [], 'acc_val': []}

print("\n🚀 Entrenando...")

for epoch in range(EPOCHS):
    # --- TRAIN ---
    modelo.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(DISPOSITIVO), labels.to(DISPOSITIVO)
        optimizador.zero_grad()
        outputs = modelo(inputs)
        loss = criterio(outputs, labels)
        loss.backward()
        optimizador.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss_train = running_loss / len(train_set)
    epoch_acc_train = correct / total

    # --- VALIDATION ---
    modelo.eval()
    running_loss_val = 0.0
    correct_val = 0
    total_val = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(DISPOSITIVO), labels.to(DISPOSITIVO)
            outputs = modelo(inputs)
            loss = criterio(outputs, labels)

            running_loss_val += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_val += labels.size(0)
            correct_val += (predicted == labels).sum().item()

    epoch_loss_val = running_loss_val / len(val_set)
    epoch_acc_val = correct_val / total_val

    # Guardar historial
    historial['loss_train'].append(epoch_loss_train)
    historial['acc_train'].append(epoch_acc_train)
    historial['loss_val'].append(epoch_loss_val)
    historial['acc_val'].append(epoch_acc_val)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | Train Loss: {epoch_loss_train:.4f} Acc: {epoch_acc_train:.4f} | Val Loss: {epoch_loss_val:.4f} Acc: {epoch_acc_val:.4f}")

# Guardar modelo
torch.save(modelo, NOMBRE_MODELO)
print("\n✅ Modelo guardado.")

# --- 5. EVALUACIÓN DETALLADA Y MÉTRICAS ---
print("\n📊 Generando Reporte Científico...")
modelo.eval()
y_true = []
y_pred = []
y_probs = []  # Para ROC-AUC

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs = inputs.to(DISPOSITIVO)
        outputs = modelo(inputs)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_probs.extend(probs[:, 1].cpu().numpy())  # Probabilidad de clase 1 (OK)

# A. Reporte de Texto
print("\n--- Reporte de Clasificación ---")
print(classification_report(y_true, y_pred, target_names=clases_nombres))

# B. Matriz de Confusión
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=clases_nombres, yticklabels=clases_nombres)
plt.title('Matriz de Confusión')
plt.ylabel('Realidad')
plt.xlabel('Predicción')
plt.savefig('matriz_confusion.png')
print("✅ Matriz de Confusión guardada como 'matriz_confusion.png'")

# C. Curvas de Aprendizaje
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(historial['loss_train'], label='Train Loss')
plt.plot(historial['loss_val'], label='Val Loss')
plt.title('Curva de Pérdida (Loss)')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(historial['acc_train'], label='Train Acc')
plt.plot(historial['acc_val'], label='Val Acc')
plt.title('Curva de Precisión (Accuracy)')
plt.legend()
plt.savefig('curvas_aprendizaje.png')
print("✅ Curvas guardadas como 'curvas_aprendizaje.png'")

# --- 6. INTERPRETABILIDAD (Grad-CAM) ---
# Esta técnica nos muestra qué parte de la imagen miró la IA
print("\n🔍 Generando mapa de calor (Grad-CAM)...")


def generar_gradcam(imagen_tensor, modelo, clase_objetivo=None):
    # Hook para obtener gradientes y activaciones de la última capa conv
    gradientes = []
    activaciones = []

    def hook_backward(module, grad_in, grad_out):
        gradientes.append(grad_out[0])

    def hook_forward(module, input, output):
        activaciones.append(output)

    # Enganchamos a la última capa de ResNet (layer4)
    target_layer = modelo.layer4[-1]
    handle_f = target_layer.register_forward_hook(hook_forward)
    handle_b = target_layer.register_full_backward_hook(hook_backward)

    # Forward
    output = modelo(imagen_tensor)
    if clase_objetivo is None:
        clase_objetivo = torch.argmax(output)

    # Backward
    modelo.zero_grad()
    output[0, clase_objetivo].backward()

    # Generar Mapa
    grads = gradientes[0].cpu().data.numpy()[0]
    fmap = activaciones[0].cpu().data.numpy()[0]

    # Global Average Pooling de gradientes
    weights = np.mean(grads, axis=(1, 2))
    cam = np.zeros(fmap.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * fmap[i, :, :]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))
    cam = cam - np.min(cam)
    cam = cam / np.max(cam)

    handle_f.remove()
    handle_b.remove()
    return cam


# Tomamos una imagen de prueba del set de validación
img_prueba, label_prueba = val_set[0]
img_tensor = img_prueba.unsqueeze(0).to(DISPOSITIVO)

# Generar Heatmap
heatmap = generar_gradcam(img_tensor, modelo)

# Superponer sobre imagen original
img_original = img_prueba.permute(1, 2, 0).cpu().numpy()
# Des-normalizar para visualizar bien
img_original = img_original * desviacion + promedio
img_original = np.clip(img_original, 0, 1)

heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
heatmap = np.float32(heatmap) / 255
cam_result = heatmap + np.float32(img_original)
cam_result = cam_result / np.max(cam_result)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(img_original)
plt.title("Imagen Original")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(cam_result)
plt.title(f"Grad-CAM (IA Atención)")
plt.axis('off')

plt.savefig('interpretabilidad_gradcam.png')
print("✅ Grad-CAM guardado como 'interpretabilidad_gradcam.png'")
print("¡Proceso Finalizado! Revisa las imágenes generadas en la carpeta.")