import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("./covid19_cases.csv")

print("Размерность:", df.shape)
print("Колонки:", df.columns.tolist())
print("Типы данных:\n", df.dtypes)
print("Уникальные страны:", df['Country/Region'].nunique())

print("\nСтатистика:\n", df.describe())

print("\nСредние значения:\n", df.mean(numeric_only=True))

print("\nМедианы:\n", df.median(numeric_only=True))
print("\nСтанд. отклонение:\n", df.std(numeric_only=True))

# Фильтрация: страны с более чем 1 млн подтверждённых случаев
high_cases = df[df['Confirmed'] > 1_000_000]
print("\nСтраны с >1 млн случаев:\n", high_cases[['Country/Region', 'Confirmed']].head())

# Сортировка по количеству смертей
print("\nТоп-5 по смертям:\n", df.sort_values(by='Deaths', ascending=False).head())

correlation_matrix = df.select_dtypes(include='number').corr()
print("\nКорреляция:\n", correlation_matrix)

df['Death Rate (%)'] = (df['Deaths'] / df['Confirmed']) * 100
print("\nСмертность (%):\n", df[['Country/Region', 'Deaths', 'Confirmed', 'Death Rate (%)']].head())

print("\nМин/макс:\n", df[['Confirmed', 'Deaths', 'Recovered', 'Active']].agg(['min', 'max']))

# Количество стран с более 100 тыс. активных случаев
print("\nСтран с активными случаями > 100000:", (df['Active'] > 100_000).sum())

# Визуализация

df.select_dtypes(include='number').hist(figsize=(10, 8), color='lightblue', edgecolor='black')
plt.suptitle("Гистограммы числовых признаков")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.boxplot(data=df[df['Death Rate (%)'] < 20], y='Death Rate (%)', color='tomato')
plt.title("Boxplot смертности (страны с <20%)")
plt.tight_layout()
plt.show()

# Топ-10 стран по смертности (%)
top10_death_rate = df[df['Confirmed'] > 10000].sort_values(by='Death Rate (%)', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=top10_death_rate, x='Death Rate (%)', y='Country/Region', hue='Country/Region', palette='Reds_r', legend=False)
plt.title("Топ-10 стран по смертности (%) (при >10K случаев)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title("Корреляционная матрица")
plt.tight_layout()
plt.show()