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
    print("Hata: Durak verisi yüklenemedi veya dosya boş.")
    exit()

# Haversine fonksiyonu (İki nokta arası mesafeyi km cinsinden hesaplar)
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0  # Dünya'nın yarıçapı km cinsinden
    lat1, lon1, lat2, lon2 = map(float, [lat1, lon1, lat2, lon2])
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c

# Mesafeler matrisini hesapla
distance_matrix = np.full((n, n), np.inf)
for i in range(n):
    for j in range(n):
        if i != j:
            d1, d2 = df.iloc[i], df.iloc[j]
            dist = haversine(d1["ENLEM"], d1["BOYLAM"], d2["ENLEM"], d2["BOYLAM"])
            distance_matrix[i][j] = dist
            distance_matrix[j][i] = dist



# GA Parametreleri
population_size = 100 # Popülasyon büyüklüğü
n_generations = 1000  # Nesil sayısı
mutation_rate = 0.02  # Mutasyon oranı (örneğin %2)
crossover_rate = 0.9  # Çaprazlama oranı (örneğin %90)
elite_count = 5      # Her nesilde korunacak en iyi birey sayısı

# Birey (kromozom) oluşturma (rastgele bir şehir dizilimi)
def create_individual(num_cities):
    individual = list(range(num_cities))
    random.shuffle(individual)
    return individual

# Popülasyon oluşturma
def create_population(pop_size, num_cities):
    return [create_individual(num_cities) for _ in range(pop_size)]

# Fitness fonksiyonu (Toplam mesafenin tersi)
def calculate_fitness(individual, dist_matrix):
    total_distance = 0
    for i in range(len(individual) - 1):
        city1_index = individual[i]
        city2_index = individual[i+1]
        total_distance += dist_matrix[city1_index][city2_index]

    # Turu tamamlamak için son şehirden ilk şehire dönüş mesafesini ekle
    total_distance += dist_matrix[individual[-1]][individual[0]]

    if total_distance == 0: # Olası bir sıfır mesafeyi engelle
         return float('inf')
    return 1.0 / total_distance

# Seçilim (Turnuva Seçilimi)
def select_parents(population, fitness_scores, num_parents):
    parents = []
    # Rulet tekerleği daha uygunluk bazlıdır.
    total_fitness = sum(fitness_scores)
    if total_fitness == 0: # Eğer tüm fitness değerleri sıfırsa (başlangıçta olabilir)
        return random.sample(population, num_parents)

    probabilities = [f / total_fitness for f in fitness_scores]
    # Olasılıklara göre num_parents kadar birey seç (aynı birey birden fazla seçilebilir)
    selected_indices = np.random.choice(len(population), size=num_parents, p=probabilities, replace=True)
    parents = [population[i] for i in selected_indices]
    return parents

# Çaprazlama (Order Crossover - OX)
def crossover(parent1, parent2):
    size = len(parent1)
    child1 = [-1] * size
    child2 = [-1] * size

    # Rastgele bir alt segment seç
    start, end = sorted(random.sample(range(size), 2))

    # Segmenti birinci ebeveynden birinci çocuğa kopyala
    child1[start:end+1] = parent1[start:end+1]

    # İkinci ebeveyndeki segment dışındaki şehirleri sırasıyla birinci çocuğun kalan yerlerine yerleştir
    current_parent2_pos = 0
    for i in range(size):
        if child1[ (end + 1 + i) % size ] == -1: # Eğer çocukta o pozisyon boşsa
            # İkinci ebeveynde sıradaki şehri bul
            city_to_place = parent2[current_parent2_pos]
            while city_to_place in child1: # Şehir zaten çocukta var mı kontrol et
                current_parent2_pos += 1
                city_to_place = parent2[current_parent2_pos]

            # Şehri çocuğa yerleştir
            child1[ (end + 1 + i) % size ] = city_to_place

    # Aynı işlemi ikinci çocuk için ebeveynlerin rolünü değiştirerek yap
    child2[start:end+1] = parent2[start:end+1]
    current_parent1_pos = 0
    for i in range(size):
         if child2[ (end + 1 + i) % size ] == -1:
            city_to_place = parent1[current_parent1_pos]
            while city_to_place in child2:
                current_parent1_pos += 1
                city_to_place = parent1[current_parent1_pos]
            child2[ (end + 1 + i) % size ] = city_to_place


    return child1, child2

# Mutasyon (Swap Mutasyon)
# Kromozomdaki iki rastgele genin yerini değiştirir
def mutate(individual, mutation_rate):
    if random.random() < mutation_rate:
        size = len(individual)
        # Rastgele iki pozisyon seç
        idx1, idx2 = random.sample(range(size), 2)
        # Genlerin yerini değiştir
        individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
    return individual

# Yeni nesil oluşturma
def evolve_population(population, dist_matrix, mutation_rate, crossover_rate, elite_count):
    fitness_scores = [calculate_fitness(ind, dist_matrix) for ind in population]
    new_population = []

    # Elitizmi uygula (en iyi bireyleri doğrudan yeni nesile aktar)
    elite_indices = sorted(range(len(population)), key=lambda i: fitness_scores[i], reverse=True)[:elite_count]
    for i in elite_indices:
        new_population.append(population[i])

    # Yeni nesli çaprazlama ve mutasyon ile doldur
    while len(new_population) < len(population):
        # Ebeveyn seç
        parents = select_parents(population, fitness_scores, 2)
        parent1, parent2 = parents[0], parents[1]

        # Çaprazlama yap
        if random.random() < crossover_rate:
            child1, child2 = crossover(parent1, parent2)
        else: # Çaprazlama olmazsa ebeveynler doğrudan çocuk olur
            child1, child2 = parent1[:], parent2[:] # Kopyalarını al

        # Mutasyon yap
        child1 = mutate(child1, mutation_rate)
        child2 = mutate(child2, mutation_rate)

        # Yeni nesile ekle
        new_population.append(child1)
        if len(new_population) < len(population):
            new_population.append(child2)

    return new_population



# Başlangıç popülasyonunu oluştur
population = create_population(population_size, n)

best_individual = None
best_fitness = -float('inf')
best_tour_distance = float('inf')

# Nesilleri evrimleştir
for generation in range(n_generations):
    population = evolve_population(population, distance_matrix, mutation_rate, crossover_rate, elite_count)

    # En iyi bireyi ve fitness değerini bul
    current_best_individual = None
    current_best_fitness = -float('inf')

    for individual in population:
        fitness = calculate_fitness(individual, distance_matrix)
        if fitness > current_best_fitness:
            current_best_fitness = fitness
            current_best_individual = individual

    current_best_tour_distance = 1.0 / current_best_fitness if current_best_fitness > 0 else float('inf')


    # Genel en iyi bireyi güncelle
    if current_best_fitness > best_fitness:
        best_fitness = current_best_fitness
        best_individual = current_best_individual[:] # Kopyasını sakla
        best_tour_distance = current_best_tour_distance




# Sonuçları yazdır
print("Genetik Algoritma ile Çözülen TSP")
print("------------------------------------")
print("Toplam Nesil Sayısı:", n_generations)
print("Popülasyon Büyüklüğü:", population_size)
print("Mutasyon Oranı:", mutation_rate)
print("Çaprazlama Oranı:", crossover_rate)
print("Elit Sayısı:", elite_count)
print("-" * 20)

if best_individual:
    # En iyi yol (index)
    print("En iyi yol (index):", best_individual)

    # En iyi yol (durak ID)
    best_path_ids = [durak_ids[i] for i in best_individual]
    print("En iyi yol (durak ID):", best_path_ids)

    # Toplam mesafe
    print("Toplam mesafe:", round(best_tour_distance, 3), "km")


else:
    print("GA bir çözüm bulamadı.")

