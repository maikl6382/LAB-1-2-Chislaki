import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.datasets import load_iris

np.random.seed(67)

A = np.random.normal(0, 1, 1000)
B = np.random.uniform(-3, 3, 1000)
C1 = np.random.normal(-2, 0.5, 500)
C2 = np.random.normal(2, 0.5, 500)
C = np.concatenate((C1, C2))
np.random.shuffle(C)

pd.DataFrame({'A': A, 'B': B, 'C': C}).to_csv('samples.csv', index=False)

iris = load_iris(as_frame=True)

df = iris.data.copy()
df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
df['species'] = iris.target.map(dict(enumerate(iris.target_names)))

print("Первые пять строк:")
print(df.head())

print("\nРазмер таблицы:")
print(df.shape)

print("\nТипы данных:")
print(df.dtypes)

print("\nКоличество пропусков:")
print(df.isnull().sum())

print("\nКоличество каждого вида:")
print(df['species'].value_counts())

x = pd.concat([
    pd.Series(A, name='A'),
    pd.Series(B, name='B'),
    pd.Series(C, name='C'),
    df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
], axis=1)

stats = pd.DataFrame({
    'Количество': x.count(),
    'Минимум': x.min(),
    'Максимум': x.max(),
    'Среднее': x.mean(),
    'Медиана': x.median(),
    'Станд. отклонение': x.std(),
    'Q0.25': x.quantile(0.25),
    'Q0.75': x.quantile(0.75)
})

stats['Размах'] = stats['Максимум'] - stats['Минимум']
stats['IQR'] = stats['Q0.75'] - stats['Q0.25']

print("\nСтатистические характеристики:")
print(stats.round(3).to_string())

print("\nСтатистика petal_length по видам:")
print(df.groupby('species')['petal_length'].agg(
    ['count', 'mean', 'median', 'std']
).round(3))

print("\nКвартили petal_length по видам:")
q = df.groupby('species')['petal_length'].quantile([0.25, 0.75]).unstack()
q['IQR'] = q[0.75] - q[0.25]
print(q.round(3))

A_sorted = np.sort(A)

print("\nПервые пять элементов A:")
print(A_sorted[:5])

print("\nПоследние пять элементов A:")
print(A_sorted[-5:])

print("\nНаибольшее стандартное отклонение:")
print(stats.loc[['A', 'B', 'C'], 'Станд. отклонение'].idxmax())

print("\nНаибольший IQR среди признаков Iris:")
print(stats.loc[
    ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
    'IQR'
].idxmax())

bins = np.linspace(min(A.min(), B.min(), C.min()),
                   max(A.max(), B.max(), C.max()), 21)

fig, ax = plt.subplots(3, 1, figsize=(8, 10))

for i, data in enumerate([A, B, C]):
    ax[i].hist(data, bins=bins)
    ax[i].axvline(np.mean(data), color='red', label='Среднее')
    ax[i].axvline(np.median(data), color='green', linestyle='--', label='Медиана')
    ax[i].set_title(['A', 'B', 'C'][i])
    ax[i].set_ylabel('Число наблюдений')
    ax[i].legend()

ax[2].set_xlabel('Значение')
plt.suptitle('Гистограммы выборок A, B и C')
plt.tight_layout()
plt.savefig('histograms.png')
plt.close()

fig = make_subplots(rows=3, cols=1,
                    subplot_titles=['A', 'B', 'C'])

for i, data in enumerate([A, B, C]):
    counts, edges = np.histogram(data, bins=bins)
    fig.add_trace(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts,
                  width=edges[1] - edges[0], name=['A', 'B', 'C'][i]),
                  row=i+1, col=1)
    fig.add_vline(x=np.mean(data), line_color='red', row=i+1, col=1)
    fig.add_vline(x=np.median(data), line_color='green', line_dash='dash', row=i+1, col=1)
    fig.update_yaxes(title_text='Число наблюдений', row=i+1, col=1)

fig.update_xaxes(title_text='Значение', row=3, col=1)
fig.update_layout(title='Гистограммы A, B, C (красная линия - среднее, зелёный пунктир - медиана)',
                  height=800)
fig.write_html('histograms.html')

fig, ax = plt.subplots(1, 3, figsize=(12, 4))

for i, n in enumerate([5, 15, 40]):
    ax[i].hist(C, bins=n)
    ax[i].set_title(str(n) + ' интервалов')
    ax[i].set_xlabel('Значение')
    ax[i].set_ylabel('Количество')

plt.suptitle('Выборка C при разном числе интервалов')
plt.tight_layout()
plt.savefig('histogram_C.png')
plt.close()

counts = df['species'].value_counts()
shares = counts / len(df) * 100

fig, ax = plt.subplots()
bars = ax.bar(counts.index, counts.values)

for i, bar in enumerate(bars):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height(),
            str(counts.values[i]) + ' (' + str(round(shares.iloc[i], 1)) + '%)',
            ha='center')

ax.set_title('Количество ирисов каждого вида')
ax.set_ylim(0, 55)
ax.set_xlabel('Вид')
ax.set_ylabel('Количество')
plt.tight_layout()
plt.savefig('iris_counts.png')
plt.close()

groups = [df[df['species'] == s]['petal_length']
          for s in iris.target_names]

fig, ax = plt.subplots()
ax.boxplot(groups, tick_labels=iris.target_names)
ax.set_title('Длина лепестков разных видов')
ax.set_xlabel('Вид ириса')
ax.set_ylabel('Длина лепестка, см')
plt.tight_layout()
plt.savefig('boxplot.png')
plt.close()


plt.figure(figsize=(7, 5))

for species in iris.target_names:
    part = df[df['species'] == species]
    plt.scatter(part['petal_length'], part['petal_width'], label=species)

plt.xlabel('Длина лепестка, см')
plt.ylabel('Ширина лепестка, см')
plt.title('Длина и ширина лепестка')
plt.legend()
plt.tight_layout()
plt.savefig('scatter.png')
plt.close()
features = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
corr = features.corr()

fig = go.Figure(data=go.Heatmap(
    z=corr.values,
    x=corr.columns,
    y=corr.columns,
    colorscale='RdBu',
    zmin=-1,
    zmax=1,
    text=corr.round(2).values,
    texttemplate='%{text}'
))

fig.update_layout(
    title='Корреляционная матрица Iris',
    xaxis_title='Признаки',
    yaxis_title='Признаки'
)

fig.write_html('correlation.html')

corr_values = corr.abs()

for column in corr_values.columns:
    corr_values.loc[column, column] = 0

pair = corr_values.unstack().idxmax()

print("Пара признаков с наибольшей корреляцией:")
print(pair)

synthetic = {'A': A, 'B': B, 'C': C}
colors = ['blue', 'orange', 'green']

fig, ax = plt.subplots(figsize=(8, 5))

for (name, values), color in zip(synthetic.items(), colors):
    values_sorted = np.sort(values)
    y = np.arange(1, len(values_sorted) + 1) / len(values_sorted)
    x_plot = np.insert(values_sorted, 0, values_sorted[0])
    y_plot = np.insert(y, 0, 0)

    ax.step(x_plot, y_plot, where='post', label=name, color=color)
    ax.axvline(np.median(values), color=color, linestyle='--', label=f'Медиана {name}')

ax.axhline(0.5, color='gray', linestyle=':')
ax.set_title('Эмпирические функции распределения A, B, C')
ax.set_xlabel('Значение')
ax.set_ylabel('Накопленная доля наблюдений')
ax.set_ylim(0, 1)
ax.legend()
ax.grid()
plt.tight_layout()
plt.savefig('ecdf_synthetic.png')
plt.close()

fig = go.Figure()

for (name, values), color in zip(synthetic.items(), colors):
    values_sorted = np.sort(values)
    y = np.arange(1, len(values_sorted) + 1) / len(values_sorted)
    x_plot = np.insert(values_sorted, 0, values_sorted[0])
    y_plot = np.insert(y, 0, 0)

    fig.add_trace(go.Scatter(
        x=x_plot,
        y=y_plot,
        mode='lines',
        line_shape='hv',
        name=name,
        line_color=color
    ))
    fig.add_vline(x=np.median(values), line_dash='dash', line_color=color)

fig.add_hline(y=0.5, line_dash='dot')
fig.update_layout(
    title='Эмпирические функции распределения A, B, C',
    xaxis_title='Значение',
    yaxis_title='Накопленная доля наблюдений',
    yaxis=dict(range=[0, 1])
)
fig.write_html('ecdf_synthetic.html')

fig, ax = plt.subplots(figsize=(8, 5))

for species, color in zip(iris.target_names, colors):
    values = df.loc[df['species'] == species, 'petal_length'].to_numpy()
    values_sorted = np.sort(values)
    y = np.arange(1, len(values_sorted) + 1) / len(values_sorted)
    x_plot = np.insert(values_sorted, 0, values_sorted[0])
    y_plot = np.insert(y, 0, 0)

    ax.step(x_plot, y_plot, where='post', label=species, color=color)
    ax.axvline(np.median(values), color=color, linestyle='--', label=f'Медиана {species}')

ax.axhline(0.5, color='gray', linestyle=':')
ax.set_title('Эмпирические функции распределения Iris')
ax.set_xlabel('Длина лепестка, см')
ax.set_ylabel('Накопленная доля наблюдений')
ax.set_ylim(0, 1)
ax.legend()
ax.grid()
plt.tight_layout()
plt.savefig('ecdf_iris.png')
plt.close()

fig = go.Figure()

for species, color in zip(iris.target_names, colors):
    values = df.loc[df['species'] == species, 'petal_length'].to_numpy()
    values_sorted = np.sort(values)
    y = np.arange(1, len(values_sorted) + 1) / len(values_sorted)
    x_plot = np.insert(values_sorted, 0, values_sorted[0])
    y_plot = np.insert(y, 0, 0)

    fig.add_trace(go.Scatter(
        x=x_plot,
        y=y_plot,
        mode='lines',
        line_shape='hv',
        name=species,
        line_color=color
    ))
    fig.add_vline(x=np.median(values), line_dash='dash', line_color=color)

fig.add_hline(y=0.5, line_dash='dot')
fig.update_layout(
    title='Эмпирические функции распределения Iris',
    xaxis_title='Длина лепестка, см',
    yaxis_title='Накопленная доля наблюдений',
    yaxis=dict(range=[0, 1])
)
fig.write_html('ecdf_iris.html')

print('\nДоля растений с длиной лепестка не более 4 см:')

for species in iris.target_names:
    values = df.loc[df['species'] == species, 'petal_length']
    count = (values <= 4).sum()
    print(f'{species}: {count} из {len(values)}, доля = {count / len(values):.2f}')

values = df.loc[df['species'] == 'versicolor', 'petal_length'].to_numpy()

n = len(values)
original_mean = np.mean(values)
original_median = np.median(values)

bootstrap_means = []
bootstrap_medians = []

for i in range(1000):
    sample = np.random.choice(values, size=n, replace=True)
    bootstrap_means.append(np.mean(sample))
    bootstrap_medians.append(np.median(sample))

bootstrap_results = pd.DataFrame({
    'mean': bootstrap_means,
    'median': bootstrap_medians
})

bootstrap_results.to_csv('bootstrap_results.csv', index=False)

print('\nИсходное среднее:', original_mean)
print('Исходная медиана:', original_median)

print('\nСтандартное отклонение бутстреп-оценок:')
print(bootstrap_results.std())

fig, ax = plt.subplots(1, 2, figsize=(11, 5))

ax[0].hist(bootstrap_means, bins=20)
ax[0].axvline(original_mean, color='red', linestyle='--', label='Исходное среднее')
ax[0].set_title('Бутстреп среднего')
ax[0].set_xlabel('Среднее, см')
ax[0].set_ylabel('Количество')
ax[0].legend()

ax[1].hist(bootstrap_medians, bins=20)
ax[1].axvline(original_median, color='red', linestyle='--', label='Исходная медиана')
ax[1].set_title('Бутстреп медианы')
ax[1].set_xlabel('Медиана, см')
ax[1].set_ylabel('Количество')
ax[1].legend()

plt.tight_layout()
plt.savefig('bootstrap.png')
plt.close()