import pandas as pd
import numpy as np
import random
from math import radians, sin, cos, sqrt, atan2

# Veri oku
try:
    file = pd.read_csv("durak-listesi-ve-koordinatlar.csv",encoding="utf-16",sep="\t")
    file = file.dropna()
    file['ENLEM'] = pd.to_numeric(file['ENLEM'].astype(str).str.replace(',', '.'), errors='ignore')
    file['BOYLAM'] = pd.to_numeric(file['BOYLAM'].astype(str).str.replace(',', '.'), errors='ignore')
    df = file.head(10) 
    durak_ids = list(df["DURAK ID"])
except FileNotFoundError:
    print("Hata: 'durak-listesi-ve-koordinatlar.csv' dosyası bulunamadı.")
    print("Lütfen dosya adını kontrol edin veya dosyanın mevcut olduğundan emin olun.")
    exit() # Dosya bulunamazsa programı sonlandır

n = len(durak_ids)
if n == 0:
    print("Hata: Durak verisi yüklenemedi veya dosya boş.")
    exit()

# Haversine fonksiyonu
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(float, [lat1, lon1, lat2, lon2])
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c

# Mesafe matrisi
distance_matrix = np.full((n, n), np.inf)
for i in range(n):
    for j in range(n):
        if i != j:
            d1 = df.iloc[i]
            d2 = df.iloc[j]
            dist = haversine(d1["ENLEM"], d1["BOYLAM"], d2["ENLEM"], d2["BOYLAM"])
            distance_matrix[i][j] = dist
            distance_matrix[j][i] = dist

# ACO Parametreleri
n_ants = 10
n_iterations = 1000
alpha = 1.0   # feromon etkisi
beta = 5.0    # mesafe etkisi
evaporation_rate = 0.5
pheromone_constant = 100.0

# Başlangıç feromonları
pheromone = np.ones((n, n))

def calculate_probability(i, visited, pheromone, distance_matrix):
    probabilities = []
    denom = 0.0
    for j in range(n):
        if j not in visited:
            p = (pheromone[i][j] ** alpha) * ((1.0 / (distance_matrix[i][j] + 1e-10)) ** beta)
            probabilities.append((j, p))
            denom += p
    if denom == 0:
        return []
    return [(j, p / denom) for (j, p) in probabilities]

def select_next_node(probabilities):
    r = random.random()
    cumulative = 0.0
    for node, prob in probabilities:
        cumulative += prob
        if r <= cumulative:
            return node
    return probabilities[-1][0]

def path_cost(path, distance_matrix):
    return sum(distance_matrix[path[i]][path[i+1]] for i in range(len(path)-1))

# ACO döngüsü
best_path = None
best_cost = float("inf")

for iteration in range(n_iterations):
    all_paths = []
    all_costs = []
    
    for ant in range(n_ants):
        start = random.randint(0, n - 1)
        path = [start]
        while len(path) < n:
            probs = calculate_probability(path[-1], path, pheromone, distance_matrix)
            if not probs:
                break
            next_node = select_next_node(probs)
            path.append(next_node)
        
        cost = path_cost(path, distance_matrix)
        all_paths.append(path)
        all_costs.append(cost)
        
        if cost < best_cost:
            best_cost = cost
            best_path = path[:]

    # Feromon güncelleme
    pheromone *= (1 - evaporation_rate)
    for path, cost in zip(all_paths, all_costs):
        for i in range(len(path) - 1):
            a, b = path[i], path[i+1]
            pheromone[a][b] += pheromone_constant / (cost + 1e-10)
            pheromone[b][a] = pheromone[a][b]  # yönsüz

# Sonuç
print("En kısa yol (düğüm indexleri):", best_path)
print("En kısa yol (durak ID'leri):", [durak_ids[i] for i in best_path])
print("Toplam mesafe:", round(best_cost, 3), "km")
