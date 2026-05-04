import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

df = pd.read_csv("data_dropout.csv")

X = df.drop("Target", axis=1)
y = df["Target"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

model = Sequential([
    Dense(64, activation="relu", input_shape=(X_train.shape[1],)),
    Dense(32, activation="relu"),
    Dense(16, activation="relu"),
    Dense(len(label_encoder.classes_), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, callbacks=[early_stop])

loss, acc = model.evaluate(X_test, y_test)
print("Accuracy:", acc)

feature_names = list(X.columns)

samples = {
    "Profil Mahasiswa A": df[df["Target"] == "Dropout"].drop("Target", axis=1).iloc[0].to_dict(),
    "Profil Mahasiswa B": df[df["Target"] == "Enrolled"].drop("Target", axis=1).iloc[0].to_dict(),
    "Profil Mahasiswa C": df[df["Target"] == "Graduate"].drop("Target", axis=1).iloc[0].to_dict()
}

model.save("model_dropout.h5")

pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(label_encoder, open("label_encoder.pkl", "wb"))
pickle.dump(samples, open("samples.pkl", "wb"))
pickle.dump(feature_names, open("feature_names.pkl", "wb"))

print("MODEL FINAL BERHASIL DISIMPAN")