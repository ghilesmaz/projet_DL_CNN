import os, random, numpy as np, matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import load_img, img_to_array, ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# 1. paramètres principaux
dataset_dir = "dataset"  # dossier contenant les images
brands = ["audi","bmw","ford","honda","mercedes","nissan","toyota","volkswagen","chevrolet","tesla"]
IMG_SIZE = (64, 64)  # taille des images
BATCH = 32  # taille du batch
SEED = 25  # graine pour la reproductibilité
EPOCHS = 40  # nombre d'époques
AUGMENT_PER_IMAGE = 50  # nombre d'images générées par image originale

np.random.seed(SEED)
random.seed(SEED)

# 2. chargement des images et création des labels
images, labels = [], []
for idx, brand in enumerate(brands):
    folder = os.path.join(dataset_dir, brand)
    if not os.path.exists(folder):
        print(f"dossier manquant: {folder}")
        continue
    files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg",".jpeg",".png"))]
    print(f"{brand}: {len(files)} images")
    for fn in files:
        try:
            img = load_img(os.path.join(folder, fn), target_size=IMG_SIZE)  # charger l'image
            arr = img_to_array(img)  # convertir en tableau numpy
            images.append(arr)
            labels.append(idx)  # index de la marque
        except Exception as e:
            print(f"erreur sur {fn}: {e}")

X = np.array(images, dtype="float32")
y = np.array(labels)

print("total images originales:", len(X))
print("distribution des classes:", Counter(y))

# 3. augmentation des images pour avoir plus de données
aug = ImageDataGenerator(
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.4,
    brightness_range=[0.5, 1.5],
    channel_shift_range=30,
    horizontal_flip=True,
    fill_mode='nearest'
)

X_augmented, y_augmented = [], []

print("augmentation en cours...")
for i in range(len(X)):
    img = X[i].reshape((1,) + X[i].shape)  # ajouter dimension batch
    label = y[i]
    gen = aug.flow(img, batch_size=1, seed=SEED)
    for _ in range(AUGMENT_PER_IMAGE):
        X_augmented.append(next(gen)[0].astype("float32"))
        y_augmented.append(label)
    
    if (i+1) % 30 == 0:
        print(f"progression: {i+1}/{len(X)}")

# fusion des images originales et augmentées
X_total = np.concatenate([X, np.array(X_augmented)])
y_total = np.concatenate([y, np.array(y_augmented)])
print("total images après augmentation:", len(X_total))
print("distribution finale:", Counter(y_total))

# 4. normaliser les pixels entre 0 et 1
X_total = X_total / 255.0

# 5. diviser en train / validation / test
#15% pour le test
X_temp, X_test, y_temp, y_test = train_test_split(
    X_total, y_total, test_size=0.15, stratify=y_total, random_state=SEED
)
#division des 85% restantes en 18% pour validation et 82% pour l'entrainement
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.18, stratify=y_temp, random_state=SEED
)

print("split des données:")
print("train:", X_train.shape[0], "images")
print("validation:", X_val.shape[0], "images")
print("test:", X_test.shape[0], "images")

# 6. calculer les poids de classe pour équilibrer le dataset
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = dict(enumerate(class_weights))
print("poids des classes calculés:", class_weight_dict)

# 7. créer le modèle cnn
model = Sequential([
    # bloc 1: convolution + pooling + dropout
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(64, 64, 3)), # extrait des motifs/traits de l'image avec 32 filtres 3x3
    BatchNormalization(), # normalise les activations pour stabiliser et accélérer l'entraînement
    MaxPooling2D((2,2)), # réduit la taille de l'image en gardant les caractéristiques principales
    Dropout(0.15),  # ignore 15% des neurones pour éviter le surapprentissage

    # bloc 2: convolution + pooling + dropout
    Conv2D(64, (3,3), activation='relu', padding='same'), 
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.15),

    # bloc 3: convolution + pooling + dropout
    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
    Dropout(0.2),

    # couches fully connected
    Flatten(), # aplatit les cartes de caractéristiques en un vecteur 1D
    Dense(256, activation='relu'), # 1ere couche dense de 256 neurones pour apprendre des combinaisons de traits
    BatchNormalization(),
    Dropout(0.3),
    Dense(128, activation='relu'), #2e couche : 128 neurones
    Dropout(0.2),
    Dense(len(brands), activation='softmax')   # couche de sortie (10 neurones pour chaque marque), softmax pour obtenir les probabilités de chaque classe
])

# 8. compiler le modèle
optimizer = Adam(learning_rate=0.002)
model.compile(
    optimizer=optimizer, 
    loss='sparse_categorical_crossentropy',  # fonction de perte 
    metrics=['accuracy']
)

print("architecture du modèle:")
model.summary()

# 9. callbacks pour arrêter ou réduire lr et sauvegarder le meilleur modèle
early = EarlyStopping(
    monitor='val_loss', 
    patience=15,
    restore_best_weights=True,
    verbose=1 # on affiche les informations pendant l'arrêt anticipé
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.5, 
    patience=5, 
    min_lr=1e-7,
    verbose=1
)
checkpoint = ModelCheckpoint(
    "best_model_cnn.keras", 
    monitor='val_accuracy', 
    save_best_only=True, 
    verbose=1
)

# 10. entrainer le modèle

MODEL_PATH = "best_model_cnn.keras"

if os.path.exists(MODEL_PATH):
    print("\n Modèle déjà entraîné trouvé, chargement des poids...")
    model.load_weights(MODEL_PATH)
    history = None  # pas d'historique d'entraînement cette fois
else:
    print("début de l'entraînement...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=BATCH,
        epochs=EPOCHS,
        class_weight=class_weight_dict,
        callbacks=[early, reduce_lr, checkpoint],
        verbose=1
        )

# 11. evaluation sur le test
model.load_weights("best_model_cnn.keras")  # charger le meilleur modèle
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("résultats finaux sur le test:")
print("accuracy:", acc*100, "%")
print("loss:", loss)

# 12. rapport de classification
y_pred = model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)
print("rapport de classification:")
print(classification_report(y_test, y_pred_classes, target_names=brands, digits=3))

# 13. matrice de confusion
cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(12, 10))
plt.imshow(cm, cmap='Blues', interpolation='nearest')
plt.title('matrice de confusion')
plt.ylabel('vraie classe')
plt.xlabel('classe prédite')
plt.xticks(ticks=np.arange(len(brands)), labels=brands, rotation=45, ha='right')
plt.yticks(ticks=np.arange(len(brands)), labels=brands)
plt.colorbar()

thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black",
                 fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

# 14. courbes d'apprentissage
if history is not None:
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='train accuracy')
    plt.plot(history.history['val_accuracy'], label='validation accuracy')
    plt.title('evolution de l\'accuracy')
    plt.xlabel('epoch')
    plt.ylabel('accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='train loss')
    plt.plot(history.history['val_loss'], label='validation loss')
    plt.title('evolution de la loss')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    plt.show()

else:
    print("\n Modèle chargé depuis le disque, pas d'entraînement.")

## on teste l'image qu'on veut afin de prédire sa marque
image_path = "images_test/000292443_600x400_c.jpg"   
img = load_img(image_path, target_size=(64, 64))  
img_array = img_to_array(img)

img_array = img_array / 255.0

img_array = np.expand_dims(img_array, axis=0)

probs = model.predict(img_array)
pred_class = np.argmax(probs, axis=1)[0]

print(f"Prédiction : {brands[pred_class]}")
print("Probabilités par classe :")
for brand, prob in zip(brands, probs[0]):
    print(f"{brand}: {prob*100:.5f}%")
    


