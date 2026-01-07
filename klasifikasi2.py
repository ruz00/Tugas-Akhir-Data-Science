import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("mental_health_workplace_survey.csv")

features = [
    'Age',
    'WorkHoursPerWeek',
    'StressLevel',
    'JobSatisfaction',
    'SleepHours'
]

target = 'BurnoutRisk'

df = df[features + [target]].dropna()

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = KNeighborsClassifier(
    n_neighbors=3,
    weights='distance'
)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

print("Akurasi:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

new_employee = pd.DataFrame({
    'Age': [45],
    'WorkHoursPerWeek': [60],
    'StressLevel': [8],
    'JobSatisfaction': [3],
    'SleepHours': [4]
})

new_employee = new_employee[X.columns]
new_employee_scaled = scaler.transform(new_employee)

prediction = model.predict(new_employee_scaled)

print("\nPrediksi Burnout Risk Karyawan Baru:", prediction[0])