import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ===============================
# 1. Load Dataset
# ===============================
df = pd.read_csv("Salary_dataset.csv")

# Tampilkan 5 data awal
print(df.head())

# ===============================
# 2. Visualisasi Data Awal
# ===============================
plt.figure(figsize=(8, 5))
plt.scatter(df['YearsExperience'], df['Salary'])
plt.xlabel('Pengalaman Kerja (Tahun)')
plt.ylabel('Gaji')
plt.title('Hubungan Pengalaman Kerja dan Gaji')
plt.grid(True)
plt.show()

# ===============================
# 3. Pisahkan Fitur & Target
# ===============================
X = df[['YearsExperience']]
y = df['Salary']

# ===============================
# 4. Split Data Latih & Uji
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# 5. Model Regresi Linear
# ===============================
model = LinearRegression()
model.fit(X_train, y_train)

# ===============================
# 6. Prediksi & Evaluasi
# ===============================
y_pred = model.predict(X_test)

r_squared = model.score(X_test, y_test)
print("\nNilai R-Squared:", r_squared)

# ===============================
# 7. Visualisasi Hasil Prediksi
# ===============================
plt.figure(figsize=(8, 5))
plt.scatter(X_test, y_test, label='Data Aktual')
plt.plot(X_test, y_pred, color='red', label='Hasil Prediksi')
plt.xlabel('Pengalaman Kerja (Tahun)')
plt.ylabel('Gaji')
plt.title('Prediksi Gaji Berdasarkan Pengalaman Kerja')
plt.legend()
plt.grid(True)
plt.show()

# ===============================
# 8. Prediksi Data Baru
# ===============================
new_experience = [[5]]  # 5 tahun pengalaman
predicted_salary = model.predict(new_experience)

print("Prediksi gaji untuk pengalaman 5 tahun:", predicted_salary[0])