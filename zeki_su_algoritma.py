import pandas as pd
import numpy as np
import random
from math import radians, sin, cos, sqrt, atan2

# Veri oku
try:
    file = pd.read_csv("durak-listesi-ve-koordinatlar.csv",encoding="utf-16",sep="\t")
    file['ENLEM'] = pd.to_numeric(file['ENLEM'].astype(str).str.replace(',', '.'), errors='coerce')
    file['BOYLAM'] = pd.to_numeric(file['BOYLAM'].astype(str).str.replace(',', '.'), errors='coerce')
    file.dropna(subset=['ENLEM', 'BOYLAM'], inplace=True)
    file.reset_index(drop=True, inplace=True)
    df = file
    durak_ids = list(df["DURAK ID"])
except FileNotFoundError:
    print("Hata: 'durak-listesi-ve-koordinatlar.csv' dosyası bulunamadı.")
    print("Lütfen dosya adını kontrol edin veya dosyanın mevcut olduğundan emin olun.")
    exit() # Dosya bulunamazsa programı sonlandır

n = len(durak_ids)
if n == 0:
    print("Hata: Durak verisi yüklenemedi.")
    exit()

# Haversine
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(float, [lat1, lon1, lat2, lon2])
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c

distance_matrix = np.full((n, n), np.inf)
for i in range(n):
    for j in range(n):
        if i != j:
            d1, d2 = df.iloc[i], df.iloc[j]
            dist = haversine(d1["ENLEM"], d1["BOYLAM"], d2["ENLEM"], d2["BOYLAM"])
            distance_matrix[i][j] = dist
            distance_matrix[j][i] = dist

# Soil matrisi
soil = np.ones((n, n)) * 1000.0

# Parametreler
n_drops = 10
n_iterations = 50
initial_velocity = 100.0
a, b, c = 1.0, 0.01, 1.0  # delta_soil = a / (b + c * time^2)
rho = 0.9  # toprak güncelleme oranı

# Yol seçimi
def select_next_node(current, visited, soil):
    desirabilities = []
    for j in range(n):
        if j not in visited and not np.isinf(soil[current][j]):
            s = soil[current][j]
            desirability = 1.0 / (s + 0.01)
            desirabilities.append((j, desirability))
    if not desirabilities:
        return None
    total = sum(d for (_, d) in desirabilities)
    probabilities = [(j, d / total) for (j, d) in desirabilities]
    rand = random.random()
    cum_prob = 0.0
    for (j, prob) in probabilities:
        cum_prob += prob
        if rand <= cum_prob:
            return j
    return probabilities[-1][0]

# Toprak güncelleme
def update_soil(soil, path, times):
    for i in range(len(path) - 1):
        a_, b_ = path[i], path[i+1]
        time = times[i]
        delta_soil = a / (b + c * time**2)
        new_soil = (1 - rho) * soil[a_][b_] + rho * delta_soil
        soil[a_][b_] = soil[b_][a_] = new_soil

# IWD
best_path = None
best_cost = float("inf")

for _ in range(n_iterations):
    for _ in range(n_drops):
        current = random.randint(0, n - 1)
        visited = [current]
        velocity = initial_velocity
        times = []

        while len(visited) < n:
            next_node = select_next_node(current, visited, soil)
            if next_node is None:
                break
            dist = distance_matrix[current][next_node]
            time = dist / velocity
            velocity += 1.0 / (0.01 + soil[current][next_node])  # hız artışı
            times.append(time)
            visited.append(next_node)
            current = next_node

        if len(visited) < n:
            continue  # geçersiz yol

        cost = sum(distance_matrix[visited[i]][visited[i+1]] for i in range(n - 1))

        if cost < best_cost:
            best_cost = cost
            best_path = visited[:]

        update_soil(soil, visited, times)

# Sonuç
print("En kısa yol (index):", best_path)
print("En kısa yol (durak ID):", [durak_ids[i] for i in best_path])
print("Toplam mesafe:", round(best_cost, 3), "km")
