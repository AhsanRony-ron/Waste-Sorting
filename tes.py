import tensorflow as tf
import numpy as np
import cv2

# ============================================================
# KONFIGURASI
# ============================================================
MODEL_PATH = "waste_classifier_final.keras"
IMAGE_PATH = "dataset/plastik/contoh.jpg"   # ganti sesuai gambar yang mau dipakai
PATCH_ROW = 0   # posisi awal patch (baris)
PATCH_COL = 0   # posisi awal patch (kolom)

# ============================================================
# 1. Load model, cari layer konvolusi pertama
# ============================================================
model = tf.keras.models.load_model(MODEL_PATH)

first_conv_layer = None
for layer in model.layers:
    if isinstance(layer, tf.keras.layers.Conv2D):
        first_conv_layer = layer
        break

print("Nama layer konvolusi pertama:", first_conv_layer.name)

weights_list = first_conv_layer.get_weights()
if len(weights_list) == 2:
    weights, bias = weights_list
else:
    weights = weights_list[0]
    bias = np.zeros(weights.shape[-1])

print("Bentuk kernel asli:", weights.shape)  # contoh: (3,3,3,filters)

# ============================================================
# 2. Sederhanakan ke 1 channel saja (ambil channel Red / index 0)
#    dan 1 filter saja (filter ke-0), lalu dibulatkan 2 desimal
# ============================================================
kernel_full = weights[:, :, :, 0]     # bentuk (3,3,3) -> kernel untuk filter ke-0, semua channel
kernel_1ch = kernel_full[:, :, 0]     # ambil cuma channel R (index 0) -> bentuk (3,3)
kernel_1ch_rounded = np.round(kernel_1ch, 2)

print("\n===== KERNEL (disederhanakan: 1 channel R, filter ke-0, dibulatkan) =====")
print(kernel_1ch_rounded)

bias_0 = round(float(bias[0]), 4)
print("Bias (filter ke-0):", bias_0)

# ============================================================
# 3. Ambil patch gambar asli, sederhanakan ke 1 channel juga
# ============================================================
img = cv2.imread(IMAGE_PATH)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (224, 224))
img_norm = img.astype(np.float32) / 255.0

# Ambil patch 3x3 (bukan 5x5, karena kernel MobileNetV3 defaultnya 3x3)
# Kalau dosen minta patch 5x5, ambil 5x5 lalu pakai sub-area 3x3 di dalamnya untuk 1 operasi konvolusi
patch_3x3_full = img_norm[PATCH_ROW:PATCH_ROW+3, PATCH_COL:PATCH_COL+3, :]
patch_1ch = patch_3x3_full[:, :, 0]   # ambil cuma channel R
patch_1ch_rounded = np.round(patch_1ch, 2)

print("\n===== PATCH GAMBAR (disederhanakan: 1 channel R, dibulatkan) =====")
print(patch_1ch_rounded)

# ============================================================
# 4. Hitung manual (versi Python, buat verifikasi sebelum ditulis ke papan tulis)
# ============================================================
perkalian = patch_1ch_rounded * kernel_1ch_rounded
print("\n===== HASIL PERKALIAN ELEMEN-WISE =====")
print(perkalian)

hasil_konvolusi = np.sum(perkalian)
print(f"\nJumlah semua hasil perkalian: {hasil_konvolusi:.4f}")
print(f"(Bias diabaikan dulu di versi sederhana, atau tambahkan manual: {hasil_konvolusi + bias_0:.4f})")

# ============================================================
# 5. Bandingkan dengan output asli dari program (tanpa penyederhanaan)
#    -> supaya kamu tahu versi manual ini beda seberapa jauh dari yang asli
# ============================================================
intermediate_model = tf.keras.Model(inputs=model.input, outputs=first_conv_layer.output)
img_input = np.expand_dims(img_norm, axis=0)
output_asli = intermediate_model.predict(img_input, verbose=0)

nilai_asli = output_asli[0, 0, 0, 0]  # posisi output (0,0), filter ke-0
print(f"\n===== PEMBANDING =====")
print(f"Hasil manual (disederhanakan, 1 channel, dibulatkan): {hasil_konvolusi:.4f}")
print(f"Hasil asli dari program (3 channel, presisi penuh)  : {nilai_asli:.4f}")
print("\nCatatan: perbedaan ini WAJAR karena versi manual sengaja disederhanakan")
print("(cuma 1 channel dari 3, dan angka dibulatkan) supaya bisa ditulis di papan tulis.")